import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os
from datetime import datetime
from typing import Tuple, Dict
from config.settings import settings
from models.feature_engineering import FeatureEngineer

class PricingDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class DynamicPricingModel(nn.Module):
    def __init__(self, input_size=25, hidden_sizes=[128, 64, 32], dropout_rate=0.3):
        super(DynamicPricingModel, self).__init__()
        
        layers = []
        prev_size = input_size
        
        # Build hidden layers
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            layers.append(nn.BatchNorm1d(hidden_size))
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, 1))
        layers.append(nn.Sigmoid())  # Output between 0 and 1, will be scaled later
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        output = self.network(x)
        # Scale output to price multiplier range [0.7, 1.5]
        return output * 0.8 + 0.7  # Maps [0,1] to [0.7, 1.5]

class PricingModelTrainer:
    def __init__(self):
        self.model = None
        self.feature_engineer = FeatureEngineer()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
    
    def prepare_data(self, test_size=0.2) -> Tuple[DataLoader, DataLoader]:
        """Prepare training and validation data"""
        print("Preparing training data...")
        X, y = self.feature_engineer.create_training_dataset()
        
        if len(X) == 0:
            raise ValueError("No training data available")
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Create datasets and dataloaders
        train_dataset = PricingDataset(X_train, y_train)
        val_dataset = PricingDataset(X_val, y_val)
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=settings.BATCH_SIZE, 
            shuffle=True
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=settings.BATCH_SIZE, 
            shuffle=False
        )
        
        print(f"Training samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset)}")
        print(f"Feature dimensions: {X.shape[1]}")
        
        return train_loader, val_loader
    
    def train_model(self, train_loader, val_loader, epochs=None):
        """Train the pricing model"""
        epochs = epochs or settings.EPOCHS
        
        # Initialize model
        input_size = next(iter(train_loader))[0].shape[1]
        self.model = DynamicPricingModel(input_size=input_size).to(self.device)
        
        # Loss and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=settings.LEARNING_RATE)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10)
        
        best_val_loss = float('inf')
        train_losses = []
        val_losses = []
        
        print("Starting training...")
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_X).squeeze()
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    outputs = self.model(batch_X).squeeze()
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
            
            # Calculate average losses
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            
            train_losses.append(avg_train_loss)
            val_losses.append(avg_val_loss)
            
            # Update learning rate
            scheduler.step(avg_val_loss)
            
            # Save best model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                self.save_model('best_model.pth')
            
            if epoch % 10 == 0:
                print(f'Epoch [{epoch+1}/{epochs}]')
                print(f'Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}')
        
        print(f"Training completed. Best validation loss: {best_val_loss:.6f}")
        return train_losses, val_losses
    
    def predict_price(self, product_id: int) -> float:
        """Predict optimal price multiplier for a product"""
        if self.model is None:
            self.load_model('best_model.pth')
        
        # Get features
        features = self.feature_engineer.create_feature_vector(product_id)
        
        if np.all(features == 0):
            return 1.0  # Default multiplier if no features
        
        # Make prediction
        self.model.eval()
        with torch.no_grad():
            features_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
            prediction = self.model(features_tensor).item()
        
        return prediction
    
    def save_model(self, filename: str):
        """Save the trained model"""
        os.makedirs(settings.MODEL_SAVE_PATH, exist_ok=True)
        model_path = os.path.join(settings.MODEL_SAVE_PATH, filename)
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_architecture': {
                'input_size': self.model.network[0].in_features,
                'hidden_sizes': [128, 64, 32],  # Default architecture
                'dropout_rate': 0.3
            },
            'timestamp': datetime.now().isoformat()
        }, model_path)
        
        print(f"Model saved to {model_path}")
    
    def load_model(self, filename: str):
        """Load a trained model"""
        model_path = os.path.join(settings.MODEL_SAVE_PATH, filename)
        
        if not os.path.exists(model_path):
            print(f"Model file {model_path} not found. Training new model...")
            self.train_new_model()
            return
        
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Recreate model with saved architecture
        arch = checkpoint['model_architecture']
        self.model = DynamicPricingModel(
            input_size=arch['input_size'],
            hidden_sizes=arch['hidden_sizes'],
            dropout_rate=arch['dropout_rate']
        ).to(self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded from {model_path}")
    
    def train_new_model(self):
        """Train a new model from scratch"""
        try:
            train_loader, val_loader = self.prepare_data()
            self.train_model(train_loader, val_loader)
        except Exception as e:
            print(f"Error training model: {e}")
            # Create a simple default model
            self.model = DynamicPricingModel(input_size=25).to(self.device)
    
    def evaluate_model(self, val_loader) -> Dict:
        """Evaluate model performance"""
        if self.model is None:
            return {"error": "No model available"}
        
        self.model.eval()
        predictions = []
        targets = []
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                outputs = self.model(batch_X).squeeze()
                
                predictions.extend(outputs.cpu().numpy())
                targets.extend(batch_y.cpu().numpy())
        
        mse = mean_squared_error(targets, predictions)
        r2 = r2_score(targets, predictions)
        
        return {
            "mse": mse,
            "rmse": np.sqrt(mse),
            "r2": r2,
            "predictions": predictions[:10],  # Sample predictions
            "targets": targets[:10]  # Sample targets
        }
    
    def close(self):
        self.feature_engineer.close()

# Training script
def train_pricing_model():
    trainer = PricingModelTrainer()
    try:
        # Prepare data and train
        train_loader, val_loader = trainer.prepare_data()
        train_losses, val_losses = trainer.train_model(train_loader, val_loader)
        
        # Evaluate
        metrics = trainer.evaluate_model(val_loader)
        print("Model Evaluation:")
        print(f"RMSE: {metrics['rmse']:.4f}")
        print(f"R² Score: {metrics['r2']:.4f}")
        
    except Exception as e:
        print(f"Training failed: {e}")
    finally:
        trainer.close()

if __name__ == "__main__":
    train_pricing_model()

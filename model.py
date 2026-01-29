import torch
import torch.nn as nn
from typing import Optional

class ModelPredictor:
    def __init__(self, model_path: str, device: Optional[str] = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self._load_model(model_path)
        self.model.eval()
    
    def _load_model(self, path: str):
        # Replace with YOUR model architecture
        model = YourModelClass()  # push the model here
        checkpoint = torch.load(path, map_location=self.device)
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
        return model.to(self.device)
    
    @torch.no_grad()
    def predict(self, input_data: torch.Tensor):
        input_data = input_data.to(self.device)
        return self.model(input_data).cpu().numpy()

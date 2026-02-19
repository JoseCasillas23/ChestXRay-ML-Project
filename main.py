from src.dataset import get_dataloaders
from src.model import get_model
from src.train import train_model
from src.evaluate import evaluate
import kagglehub
import os
import shutil

# Download latest version
def main():
    #path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
    dest_path = "data/chest_xray/chest_xray" 

    #if not os.path.exists(dest_path):
    #    shutil.copytree(path,dest_path)
    #print("Dataset listo en: ",dest_path)
    
    train_loader, test_loader = get_dataloaders(dest_path)

    model = get_model()

    train_model(model, train_loader, test_loader)

    evaluate(model, test_loader)

if __name__ == "__main__":
    main()
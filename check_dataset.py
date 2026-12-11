import pandas as pd
import glob
import os

csv_path = "data/skin_dataset/Labels/ISIC2018_Task3_Training_GroundTruth.csv"

df = pd.read_csv(csv_path)

images = glob.glob("data/skin_dataset/Images/*/.jpg", recursive=True)

print("CSV Columns:", df.columns.tolist())
print("Label Rows:", len(df))
print("Image Count:", len(images))

print("Dataset check completed!")
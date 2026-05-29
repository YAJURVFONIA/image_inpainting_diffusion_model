import sys
sys.path.insert(0, r"D:\project\guided-diffusion")

from guided_diffusion.image_datasets import load_data

if __name__ == '__main__':
    data = load_data(
        data_dir="D:/project/processed/train/images",
        batch_size=4,
        image_size=256,
        class_cond=False,
    )

    batch, cond = next(data)
    print(f"Batch shape : {batch.shape}")
    print(f"Min value   : {batch.min():.3f}")
    print(f"Max value   : {batch.max():.3f}")
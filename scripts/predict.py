"""Predict a COIL-100 object's class from a single image in the terminal."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.models.architectures import MODEL_NAMES, build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--model", choices=MODEL_NAMES, default="custom_cnn")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint or Path("checkpoints") / args.model / "best.pt"
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    if not checkpoint.is_file():
        parser.error(f"Trained checkpoint not found: {checkpoint}")

    pipeline = transforms.Compose(
        [
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,) * 3, (0.5,) * 3),
        ]
    )
    try:
        with Image.open(args.image) as image:
            tensor = pipeline(image.convert("RGB")).unsqueeze(0)
    except (OSError, ValueError) as error:
        parser.error(f"Cannot read image {args.image}: {error}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state.get("model", state))
    model.eval()
    with torch.inference_mode():
        probabilities = model(tensor.to(device)).softmax(1)[0]
    scores, indices = probabilities.topk(5)
    predictions = [
        {"object_id": index + 1, "confidence": score}
        for index, score in zip(indices.cpu().tolist(), scores.cpu().tolist())
    ]
    print(
        json.dumps(
            {
                "image": str(args.image),
                "model": args.model,
                "device": str(device),
                "prediction": predictions[0],
                "top5": predictions,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

import torch
import torch_neuronx
from transformers import DetrForObjectDetection, DetrImageProcessor
from PIL import Image, ImageDraw
import requests
import numpy as np
import time
import os
import random
from typing import List, Dict, Tuple, Optional

MODEL_NAME = "facebook/detr-resnet-50"
BATCH_SIZE = 1
IMAGE_SIZE = (800, 800)  # DETR typically uses 800x800
COMPILED_MODEL_PATH = "detr_neuron_compiled.pt"
CONFIDENCE_THRESHOLD = 0.7

def compile_detr_for_inferentia(
    model_name: str = MODEL_NAME,
    output_path: str = COMPILED_MODEL_PATH,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    batch_size: int = BATCH_SIZE
) -> Tuple[torch.jit.ScriptModule, DetrImageProcessor]:
    """
    Compile DETR model for AWS Inferentia 2
    
    Args:
        model_name: HuggingFace model name
        output_path: Path to save compiled model
        image_size: Input image size (height, width)
        batch_size: Batch size for compilation
        
    Returns:
        Tuple of (compiled model, processor)
    """
    print(f"Loading model: {model_name}")
    
    model = DetrForObjectDetection.from_pretrained(model_name)
    processor = DetrImageProcessor.from_pretrained(model_name)
    
    model.eval()
    
    # Create dummy input for tracing
    # DETR expects images in the format [batch, channels, height, width]
    dummy_input = torch.randn(batch_size, 3, image_size[0], image_size[1])
    
    print("Starting compilation for Inferentia 2...")
    print(f"Input shape: {dummy_input.shape}")
    
    try:
        # Compile the model for Neuron
        neuron_model = torch_neuronx.trace(
            model,
            dummy_input,
            compiler_workdir="./detr_compile_workdir",
            compiler_args=[
                "--verbose", "INFO",
                "--model-type", "transformer",
            ]
        )
        
        print("Compilation successful!")
        
        torch.jit.save(neuron_model, output_path)
        print(f"Compiled model saved to: {output_path}")
        
        return neuron_model, processor
        
    except Exception as e:
        print(f"Compilation failed: {str(e)}")
        raise


def compile_detr_backbone_only(
    model_name: str = MODEL_NAME,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    batch_size: int = BATCH_SIZE
) -> torch.jit.ScriptModule:
    """
    Compile only the DETR backbone for Inferentia 2
    Use this if the full model is too complex
    
    Args:
        model_name: HuggingFace model name
        image_size: Input image size (height, width)
        batch_size: Batch size for compilation
        
    Returns:
        Compiled backbone model
    """
    model = DetrForObjectDetection.from_pretrained(model_name)
    backbone = model.model.backbone
    backbone.eval()
    
    dummy_input = torch.randn(batch_size, 3, image_size[0], image_size[1])
    
    neuron_backbone = torch_neuronx.trace(
        backbone,
        dummy_input,
        compiler_workdir="./detr_backbone_workdir"
    )
    
    return neuron_backbone


def test_compiled_model(
    neuron_model: torch.jit.ScriptModule,
    processor: DetrImageProcessor,
    image_size: Tuple[int, int] = IMAGE_SIZE
) -> dict:
    """
    Test the compiled model with a sample image
    
    Args:
        neuron_model: Compiled Neuron model
        processor: DETR image processor
        image_size: Expected input image size
        
    Returns:
        Model outputs
    """
    print("\nTesting compiled model...")
    
    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    image = Image.open(requests.get(url, stream=True).raw)
    
    inputs = processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"]
    
    # Resize to match compilation size if needed
    if pixel_values.shape[-2:] != image_size:
        pixel_values = torch.nn.functional.interpolate(
            pixel_values,
            size=image_size,
            mode='bilinear',
            align_corners=False
        )
    
    print(f"Input tensor shape: {pixel_values.shape}")
    
    with torch.no_grad():
        outputs = neuron_model(pixel_values)
    
    print("Inference successful!")
    print(f"Output keys: {outputs.keys() if isinstance(outputs, dict) else 'tensor output'}")
    
    return outputs

class DetrInferentia2Inference: 
    def __init__(
        self,
        model_path: str = COMPILED_MODEL_PATH,
        model_name: str = MODEL_NAME,
        image_size: Tuple[int, int] = IMAGE_SIZE
    ):
        """
        Initialize the inference engine
        
        Args:
            model_path: Path to compiled model
            model_name: HuggingFace model name (for processor)
            image_size: Expected input image size
        """
        print(f"Loading compiled model from: {model_path}")
        
        self.model = torch.jit.load(model_path)
        self.model.eval()
        self.image_size = image_size
        
        # Load the processor for preprocessing
        self.processor = DetrImageProcessor.from_pretrained(model_name)
        
        # COCO class labels (DETR is trained on COCO dataset)
        self.id2label = self._get_coco_labels()
        
        print("Model loaded successfully!")
    
    def _get_coco_labels(self) -> Dict[int, str]:
        """Get COCO class labels"""
        # Standard COCO labels
        coco_labels = {
            0: 'N/A', 1: 'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle',
            5: 'airplane', 6: 'bus', 7: 'train', 8: 'truck', 9: 'boat',
            10: 'traffic light', 11: 'fire hydrant', 12: 'N/A', 13: 'stop sign',
            14: 'parking meter', 15: 'bench', 16: 'bird', 17: 'cat', 18: 'dog',
            19: 'horse', 20: 'sheep', 21: 'cow', 22: 'elephant', 23: 'bear',
            24: 'zebra', 25: 'giraffe', 26: 'N/A', 27: 'backpack', 28: 'umbrella',
            29: 'N/A', 30: 'N/A', 31: 'handbag', 32: 'tie', 33: 'suitcase',
            34: 'frisbee', 35: 'skis', 36: 'snowboard', 37: 'sports ball',
            38: 'kite', 39: 'baseball bat', 40: 'baseball glove', 41: 'skateboard',
            42: 'surfboard', 43: 'tennis racket', 44: 'bottle', 45: 'N/A',
            46: 'wine glass', 47: 'cup', 48: 'fork', 49: 'knife', 50: 'spoon',
            51: 'bowl', 52: 'banana', 53: 'apple', 54: 'sandwich', 55: 'orange',
            56: 'broccoli', 57: 'carrot', 58: 'hot dog', 59: 'pizza', 60: 'donut',
            61: 'cake', 62: 'chair', 63: 'couch', 64: 'potted plant', 65: 'bed',
            66: 'N/A', 67: 'dining table', 68: 'N/A', 69: 'N/A', 70: 'toilet',
            71: 'N/A', 72: 'tv', 73: 'laptop', 74: 'mouse', 75: 'remote',
            76: 'keyboard', 77: 'cell phone', 78: 'microwave', 79: 'oven',
            80: 'toaster', 81: 'sink', 82: 'refrigerator', 83: 'N/A', 84: 'book',
            85: 'clock', 86: 'vase', 87: 'scissors', 88: 'teddy bear',
            89: 'hair drier', 90: 'toothbrush'
        }
        return coco_labels
    
    def preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """
        Preprocess image for inference
        
        Args:
            image: PIL Image
            
        Returns:
            Preprocessed tensor
        """
        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"]
        
        # Resize to match compilation size
        if pixel_values.shape[-2:] != self.image_size:
            pixel_values = torch.nn.functional.interpolate(
                pixel_values,
                size=self.image_size,
                mode='bilinear',
                align_corners=False
            )
        
        return pixel_values
    
    def postprocess_outputs(
        self,
        outputs,
        target_sizes: torch.Tensor,
        confidence_threshold: float = CONFIDENCE_THRESHOLD
    ) -> List[Dict]:
        """
        Postprocess model outputs to get detections
        
        Args:
            outputs: Model outputs
            target_sizes: Original image sizes [height, width]
            confidence_threshold: Minimum confidence for detections
            
        Returns:
            List of detection dictionaries
        """
        if isinstance(outputs, dict):
            logits = outputs['logits']
            pred_boxes = outputs['pred_boxes']
        else:
            logits = outputs[0]
            pred_boxes = outputs[1]
        
        probs = torch.nn.functional.softmax(logits, dim=-1)
        scores, labels = probs[..., :-1].max(-1)
        
        # Convert boxes from [0, 1] to image coordinates
        # DETR outputs boxes in format [center_x, center_y, width, height]
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = pred_boxes * scale_fct[:, None, :]
        
        # Convert from center format to [x_min, y_min, x_max, y_max]
        boxes_xyxy = torch.zeros_like(boxes)
        boxes_xyxy[..., 0] = boxes[..., 0] - boxes[..., 2] / 2  # x_min
        boxes_xyxy[..., 1] = boxes[..., 1] - boxes[..., 3] / 2  # y_min
        boxes_xyxy[..., 2] = boxes[..., 0] + boxes[..., 2] / 2  # x_max
        boxes_xyxy[..., 3] = boxes[..., 1] + boxes[..., 3] / 2  # y_max
        
        results = []
        for score, label, box in zip(scores[0], labels[0], boxes_xyxy[0]):
            if score > confidence_threshold:
                results.append({
                    'score': score.item(),
                    'label': label.item(),
                    'label_name': self.id2label.get(label.item(), f"class_{label.item()}"),
                    'box': box.tolist()
                })
        
        return results
    
    def predict(
        self,
        image: Image.Image,
        confidence_threshold: float = CONFIDENCE_THRESHOLD
    ) -> Tuple[List[Dict], float]:
        """
        Run inference on an image
        
        Args:
            image: PIL Image
            confidence_threshold: Minimum confidence for detections
            
        Returns:
            Tuple of (detections list, inference time in seconds)
        """
        # Store original size for postprocessing
        original_size = torch.tensor([image.size[::-1]])  # [height, width]
        
        pixel_values = self.preprocess_image(image)
        
        with torch.no_grad():
            start_time = time.time()
            outputs = self.model(pixel_values)
            inference_time = time.time() - start_time
        
        results = self.postprocess_outputs(outputs, original_size, confidence_threshold)
        
        print(f"Inference time: {inference_time*1000:.2f}ms")
        print(f"Detected {len(results)} objects")
        
        return results, inference_time

def load_image_from_url(url: str) -> Image.Image:
    """Load image from URL"""
    response = requests.get(url, stream=True)
    return Image.open(response.raw).convert('RGB')


def load_image_from_path(path: str) -> Image.Image:
    """Load image from file path"""
    return Image.open(path).convert('RGB')


def print_detections(detections: List[Dict]):
    """Print detection results in a formatted way"""
    print("\n" + "=" * 70)
    print("DETECTION RESULTS")
    print("=" * 70)
    
    if not detections:
        print("No objects detected above confidence threshold")
        return
    
    for i, det in enumerate(detections, 1):
        print(f"\nDetection {i}:")
        print(f"  Class: {det['label_name']} (ID: {det['label']})")
        print(f"  Confidence: {det['score']:.3f}")
        print(f"  Bounding Box: [{det['box'][0]:.1f}, {det['box'][1]:.1f}, "
              f"{det['box'][2]:.1f}, {det['box'][3]:.1f}]")


def visualize_detections(
    image: Image.Image,
    detections: List[Dict],
    output_path: str = "output_detections.jpg"
) -> Image.Image:
    """
    Visualize detections on image
    
    Args:
        image: Original PIL Image
        detections: List of detection dictionaries
        output_path: Path to save visualization
        
    Returns:
        Image with drawn detections
    """
    img_draw = image.copy()
    draw = ImageDraw.Draw(img_draw)
    
    colors = {}
    
    for det in detections:
        label = det['label_name']
        box = det['box']
        score = det['score']
        
        if label not in colors:
            colors[label] = (
                random.randint(0, 255),
                random.randint(0, 255),
                random.randint(0, 255)
            )
        
        color = colors[label]
        
        # Draw bounding box
        draw.rectangle(box, outline=color, width=3)
        
        # Draw label
        text = f"{label}: {score:.2f}"
        draw.text((box[0], box[1] - 10), text, fill=color)
    
    img_draw.save(output_path)
    print(f"Visualization saved to: {output_path}")
    
    return img_draw


def run_benchmark(
    inference_engine: DetrInferentia2Inference,
    image: Image.Image,
    num_iterations: int = 100,
    warmup_iterations: int = 10
) -> Dict[str, float]:
    """
    Run performance benchmark
    
    Args:
        inference_engine: Initialized inference engine
        image: Test image
        num_iterations: Number of benchmark iterations
        warmup_iterations: Number of warmup iterations
        
    Returns:
        Dictionary with benchmark statistics
    """
    print(f"\n{'=' * 70}")
    print(f"Running benchmark with {num_iterations} iterations...")
    print(f"{'=' * 70}")
    
    print(f"Warming up ({warmup_iterations} iterations)...")
    for _ in range(warmup_iterations):
        inference_engine.predict(image)
    
    times = []
    for i in range(num_iterations):
        _, inference_time = inference_engine.predict(image)
        times.append(inference_time)
        if (i + 1) % 20 == 0:
            print(f"Completed {i + 1}/{num_iterations} iterations")
    
    times = np.array(times)
    stats = {
        'mean_ms': np.mean(times) * 1000,
        'median_ms': np.median(times) * 1000,
        'min_ms': np.min(times) * 1000,
        'max_ms': np.max(times) * 1000,
        'std_ms': np.std(times) * 1000,
        'throughput_fps': 1 / np.mean(times)
    }
    
    print(f"\n{'=' * 70}")
    print("BENCHMARK RESULTS")
    print(f"{'=' * 70}")
    print(f"Mean inference time: {stats['mean_ms']:.2f}ms")
    print(f"Median inference time: {stats['median_ms']:.2f}ms")
    print(f"Min inference time: {stats['min_ms']:.2f}ms")
    print(f"Max inference time: {stats['max_ms']:.2f}ms")
    print(f"Std deviation: {stats['std_ms']:.2f}ms")
    print(f"Throughput: {stats['throughput_fps']:.2f} images/second")
    
    return stats

def compile_and_test():
    """Compile the model and run a quick test"""
    print("=" * 70)
    print("DETR Model Compilation for AWS Inferentia 2")
    print("=" * 70)
    
    neuron_model, processor = compile_detr_for_inferentia()
    
    outputs = test_compiled_model(neuron_model, processor)
    
    print("\n" + "=" * 70)
    print("Compilation and testing complete!")
    print("=" * 70)
    
    return neuron_model, processor


def run_inference_demo():
    """Run inference demonstration with compiled model"""
    print("=" * 70)
    print("DETR Object Detection on AWS Inferentia 2")
    print("=" * 70)
    
    if not os.path.exists(COMPILED_MODEL_PATH):
        print(f"Compiled model not found at {COMPILED_MODEL_PATH}")
        print("Please run compilation first using --compile flag")
        return
    
    inference_engine = DetrInferentia2Inference(
        model_path=COMPILED_MODEL_PATH,
        model_name=MODEL_NAME
    )
    
    # Example 1: Inference on a sample image from URL
    print("\n" + "=" * 70)
    print("Example 1: Inference on COCO sample image")
    print("=" * 70)
    
    image_url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    print(f"Loading image from: {image_url}")
    image = load_image_from_url(image_url)
    print(f"Image size: {image.size}")
    
    detections, _ = inference_engine.predict(image, confidence_threshold=0.7)
    print_detections(detections)
    
    visualize_detections(image, detections, "example1_detections.jpg")
    
    # Example 2: Run benchmark
    print("\n" + "=" * 70)
    print("Example 2: Performance Benchmark")
    print("=" * 70)
    run_benchmark(inference_engine, image, num_iterations=100)
    
    # Example 3: Batch processing multiple images
    print("\n" + "=" * 70)
    print("Example 3: Processing multiple images")
    print("=" * 70)
    
    test_urls = [
        "http://images.cocodataset.org/val2017/000000039769.jpg",
        "http://images.cocodataset.org/val2017/000000397133.jpg",
        "http://images.cocodataset.org/val2017/000000037777.jpg"
    ]
    
    for idx, url in enumerate(test_urls, 1):
        print(f"\nProcessing image {idx}/{len(test_urls)}")
        try:
            img = load_image_from_url(url)
            detections, _ = inference_engine.predict(img, confidence_threshold=0.7)
            print(f"  Detected {len(detections)} objects")
            visualize_detections(img, detections, f"example3_image{idx}_detections.jpg")
        except Exception as e:
            print(f"  Error processing image: {str(e)}")
    
    print("\n" + "=" * 70)
    print("Inference demo complete!")
    print("=" * 70)


def main():
    """Main entry point with command line argument handling"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="DETR Object Detection on AWS Inferentia 2"
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Compile the model for Inferentia 2"
    )
    parser.add_argument(
        "--inference",
        action="store_true",
        help="Run inference demo with compiled model"
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path or URL to image for single inference"
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help=f"Confidence threshold for detections (default: {CONFIDENCE_THRESHOLD})"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run performance benchmark"
    )
    parser.add_argument(
        "--benchmark-iterations",
        type=int,
        default=100,
        help="Number of benchmark iterations (default: 100)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output_detections.jpg",
        help="Output path for visualization"
    )
    
    args = parser.parse_args()
    
    if not any([args.compile, args.inference, args.image, args.benchmark]):
        parser.print_help()
        print("\n" + "=" * 70)
        print("Quick Start:")
        print("  1. Compile model:  python script.py --compile")
        print("  2. Run inference:  python script.py --inference")
        print("  3. Single image:   python script.py --image <span><span style='color: rgb(150, 34, 73); font-weight: bold;'><path_or_url></span><span style='color: black; font-weight: normal;'>")
        print("  4. Benchmark:      python script.py --benchmark")
        print("=" * 70)
        return
    
    if args.compile:
        compile_and_test()
    
    if args.inference:
        run_inference_demo()
    
    if args.image:
        if not os.path.exists(COMPILED_MODEL_PATH):
            print(f"Compiled model not found. Running compilation first...")
            compile_and_test()
        
        inference_engine = DetrInferentia2Inference(
            model_path=COMPILED_MODEL_PATH,
            model_name=MODEL_NAME
        )
        
        if args.image.startswith(('http://', 'https://')):
            image = load_image_from_url(args.image)
        else:
            image = load_image_from_path(args.image)
        
        print(f"Image size: {image.size}")
        
        detections, _ = inference_engine.predict(image, confidence_threshold=args.confidence)
        print_detections(detections)
        
        visualize_detections(image, detections, args.output)
    
    if args.benchmark:
        if not os.path.exists(COMPILED_MODEL_PATH):
            print(f"Compiled model not found. Running compilation first...")
            compile_and_test()
        
        inference_engine = DetrInferentia2Inference(
            model_path=COMPILED_MODEL_PATH,
            model_name=MODEL_NAME
        )
        
        image_url = "http://images.cocodataset.org/val2017/000000039769.jpg"
        image = load_image_from_url(image_url)
        
        run_benchmark(inference_engine, image, num_iterations=args.benchmark_iterations)


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
"""
Wheat Disease Detection - Raspberry Pi 3 Inference Script
==========================================================
Optimized for Raspberry Pi 3 with 1GB RAM.

Requirements (install on Pi 3):
    sudo apt update
    sudo apt install python3-pip libatlas-base-dev
    pip3 install tflite-runtime numpy pillow
    pip3 install picamera2  # For Pi Camera (optional)

Usage:
    python3 inference.py --image path/to/image.jpg
    python3 inference.py --camera  # For camera input (press 'c' to capture)
    python3 inference.py --picamera  # For Pi Camera Module
"""

import argparse
import numpy as np
import time
import os
from PIL import Image

# Use tflite-runtime (much lighter than full TensorFlow)
try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter


class WheatDiseaseDetector:
    def __init__(self, model_path="wheat_disease_model_int8.tflite", labels_path="labels.txt"):
        """Initialize detector optimized for Pi 3."""
        print(f"Loading model: {model_path}")

        # Load TFLite model with single thread for stability on Pi 3
        self.interpreter = Interpreter(model_path=model_path, num_threads=4)
        self.interpreter.allocate_tensors()

        # Get input/output details
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        # Get input properties
        self.input_shape = tuple(self.input_details[0]['shape'][1:3])
        self.input_dtype = self.input_details[0]['dtype']
        self.is_quantized = self.input_dtype == np.uint8

        # Get quantization parameters if INT8 model
        if self.is_quantized:
            self.input_scale = self.input_details[0]['quantization'][0]
            self.input_zero = self.input_details[0]['quantization'][1]
            self.output_scale = self.output_details[0]['quantization'][0]
            self.output_zero = self.output_details[0]['quantization'][1]

        # Load labels
        with open(labels_path, 'r') as f:
            self.labels = [line.strip() for line in f.readlines()]

        print(f"Model loaded successfully!")
        print(f"  Input shape: {self.input_shape}")
        print(f"  Input type: {self.input_dtype}")
        print(f"  Quantized: {self.is_quantized}")
        print(f"  Classes: {len(self.labels)}")

    def preprocess(self, image):
        """Preprocess image for inference."""
        # Resize
        if isinstance(image, str):
            img = Image.open(image).convert('RGB')
        else:
            img = Image.fromarray(image).convert('RGB')

        img = img.resize(self.input_shape)
        img_array = np.array(img)

        # Quantize if INT8 model, otherwise normalize to float32
        if self.is_quantized:
            # For INT8: input is already 0-255, just ensure uint8
            input_data = img_array.astype(np.uint8)
        else:
            # For float32: normalize to 0-1
            input_data = (img_array / 255.0).astype(np.float32)

        return np.expand_dims(input_data, axis=0)

    def predict(self, image):
        """Run inference on an image (path or numpy array)."""
        # Preprocess
        input_data = self.preprocess(image)

        # Run inference
        start_time = time.time()
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
        inference_time = (time.time() - start_time) * 1000

        # Dequantize output if INT8 model
        if self.is_quantized and self.output_scale != 0:
            predictions = (output_data[0].astype(np.float32) - self.output_zero) * self.output_scale
        else:
            predictions = output_data[0]

        # Normalize to probabilities
        predictions = np.clip(predictions, 0, 1)
        if predictions.sum() > 0:
            predictions = predictions / predictions.sum()

        top_idx = np.argmax(predictions)
        confidence = float(predictions[top_idx])

        return {
            'class': self.labels[top_idx],
            'confidence': confidence,
            'inference_time_ms': inference_time,
            'top_5': self._get_top_k(predictions, 5)
        }

    def _get_top_k(self, predictions, k=5):
        """Get top-k predictions."""
        top_indices = np.argsort(predictions)[-k:][::-1]
        return [(self.labels[i], float(predictions[i])) for i in top_indices]

    def predict_with_usb_camera(self):
        """Run inference using USB webcam."""
        try:
            import cv2
        except ImportError:
            print("OpenCV not found. Install: pip3 install opencv-python-headless")
            return

        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)  # Lower resolution for Pi 3
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

        print("\nUSB Camera Mode")
        print("Press 'c' to capture and classify, 'q' to quit")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read from camera")
                break

            # Show frame
            cv2.imshow('Wheat Disease Detector', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = self.predict(rgb_frame)

                print(f"\n{'='*40}")
                print(f"Prediction: {result['class']}")
                print(f"Confidence: {result['confidence']:.1%}")
                print(f"Inference: {result['inference_time_ms']:.0f} ms")
                print(f"{'='*40}")

        cap.release()
        cv2.destroyAllWindows()

    def predict_with_picamera(self):
        """Run inference using Pi Camera Module."""
        try:
            from picamera2 import Picamera2
        except ImportError:
            print("picamera2 not found. Install: pip3 install picamera2")
            return

        picam = Picamera2()
        config = picam.create_still_configuration(main={"size": (320, 240)})
        picam.configure(config)
        picam.start()

        print("\nPi Camera Mode")
        print("Press Enter to capture, 'q' to quit")

        try:
            while True:
                user_input = input("\nCapture? [Enter/q]: ").strip().lower()
                if user_input == 'q':
                    break

                # Capture image
                frame = picam.capture_array()
                result = self.predict(frame)

                print(f"\n{'='*40}")
                print(f"Prediction: {result['class']}")
                print(f"Confidence: {result['confidence']:.1%}")
                print(f"Inference: {result['inference_time_ms']:.0f} ms")
                print(f"{'='*40}")

                print("\nTop 5 predictions:")
                for label, prob in result['top_5']:
                    bar = '#' * int(prob * 20)
                    print(f"  {label:20s} {prob:6.1%} {bar}")
        finally:
            picam.stop()


def main():
    parser = argparse.ArgumentParser(description='Wheat Disease Detection - Pi 3')
    parser.add_argument('--model', default='wheat_disease_model_int8.tflite',
                        help='Path to TFLite model (default: INT8 model)')
    parser.add_argument('--labels', default='labels.txt', help='Path to labels file')
    parser.add_argument('--image', help='Path to image file')
    parser.add_argument('--camera', action='store_true', help='Use USB camera')
    parser.add_argument('--picamera', action='store_true', help='Use Pi Camera Module')
    args = parser.parse_args()

    # Check if model exists
    if not os.path.exists(args.model):
        print(f"Model not found: {args.model}")
        print("Available models:")
        for f in os.listdir('.'):
            if f.endswith('.tflite'):
                print(f"  - {f}")
        return

    detector = WheatDiseaseDetector(args.model, args.labels)

    if args.picamera:
        detector.predict_with_picamera()
    elif args.camera:
        detector.predict_with_usb_camera()
    elif args.image:
        if not os.path.exists(args.image):
            print(f"Image not found: {args.image}")
            return

        result = detector.predict(args.image)

        print(f"\n{'='*50}")
        print(f"WHEAT DISEASE DETECTION RESULT")
        print(f"{'='*50}")
        print(f"Image: {args.image}")
        print(f"Prediction: {result['class']}")
        print(f"Confidence: {result['confidence']:.1%}")
        print(f"Inference time: {result['inference_time_ms']:.0f} ms")
        print(f"{'='*50}")

        print("\nTop 5 predictions:")
        for label, prob in result['top_5']:
            bar = '#' * int(prob * 20)
            print(f"  {label:20s} {prob:6.1%} {bar}")
    else:
        print("Please specify --image, --camera, or --picamera")
        print("\nExamples:")
        print("  python3 inference.py --image leaf.jpg")
        print("  python3 inference.py --camera")
        print("  python3 inference.py --picamera")


if __name__ == '__main__':
    main()

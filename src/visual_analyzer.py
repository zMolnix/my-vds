"""
VisualAnalyzer component for analyzing visual content in video files.

This module provides the VisualAnalyzer class that handles visual content analysis
using computer vision models like BLIP-2 for image description generation.
"""

import cv2
import numpy as np
from typing import List, Dict, Any, Optional
import logging
from transformers import Blip2Processor, Blip2ForConditionalGeneration
import torch
from PIL import Image

logger = logging.getLogger(__name__)


class VisualAnalysisError(Exception):
    """Exception raised when visual analysis fails."""
    pass


class VisualAnalyzer:
    """
    VisualAnalyzer handles visual content analysis of video frames.
    
    This class provides methods to extract keyframes, analyze individual frames,
    detect scene changes, and generate descriptions of visual content using
    BLIP-2 model from Hugging Face.
    """
    
    def __init__(self, model_name: str = "Salesforce/blip2-opt-2.7b", device: str = "cpu"):
        """
        Initialize VisualAnalyzer with BLIP-2 model.
        
        Args:
            model_name (str): Hugging Face model name for BLIP-2
            device (str): Device to run model on ("cpu" or "cuda")
        """
        self.model_name = model_name
        self.device = device
        self.processor = None
        self.model = None
        self._load_model()
        
    def _load_model(self):
        """Load BLIP-2 model and processor."""
        try:
            logger.info(f"Loading BLIP-2 model: {self.model_name}")
            self.processor = Blip2Processor.from_pretrained(self.model_name)
            self.model = Blip2ForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32  # Use float32 for better compatibility
            )
            self.model.to(self.device)
            logger.info("BLIP-2 model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load BLIP-2 model {self.model_name}: {e}")
            logger.info("Falling back to simple visual analysis")
            self.processor = None
            self.model = None
            
    def extract_keyframes(self, video: cv2.VideoCapture, interval_seconds: float = 2.0) -> List[np.ndarray]:
        """
        Extract keyframes from video at specified intervals.
        
        Args:
            video (cv2.VideoCapture): OpenCV VideoCapture object
            interval_seconds (float): Interval between keyframes in seconds
            
        Returns:
            List[np.ndarray]: List of extracted frames as numpy arrays
            
        Raises:
            VisualAnalysisError: If frame extraction fails
        """
        try:
            # Get video properties
            fps = video.get(cv2.CAP_PROP_FPS)
            total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if fps <= 0:
                raise VisualAnalysisError("Invalid video FPS")
                
            # Calculate frame interval
            frame_interval = int(fps * interval_seconds)
            if frame_interval <= 0:
                frame_interval = 1
                
            keyframes = []
            frame_number = 0
            
            # Reset video to beginning
            video.set(cv2.CAP_PROP_POS_FRAMES, 0)
            
            while frame_number < total_frames:
                # Set position to desired frame
                video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                
                # Read frame
                ret, frame = video.read()
                if not ret or frame is None:
                    break
                    
                keyframes.append(frame.copy())
                frame_number += frame_interval
                
            logger.info(f"Extracted {len(keyframes)} keyframes with {interval_seconds}s interval")
            return keyframes
            
        except Exception as e:
            error_msg = f"Failed to extract keyframes: {e}"
            logger.error(error_msg)
            raise VisualAnalysisError(error_msg)
            
    def analyze_frame(self, frame: np.ndarray) -> str:
        """
        Generate description for a single frame using BLIP-2.
        
        Args:
            frame (np.ndarray): Video frame as numpy array (BGR format)
            
        Returns:
            str: Generated description of the frame
        """
        try:
            # If model is not loaded, use simple analysis
            if self.model is None or self.processor is None:
                return self._simple_frame_analysis(frame)
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Convert to PIL Image
            pil_image = Image.fromarray(frame_rgb)
            
            # Process image with BLIP-2
            inputs = self.processor(pil_image, return_tensors="pt").to(self.device)
            
            # Generate description
            with torch.no_grad():
                generated_ids = self.model.generate(**inputs, max_length=50)
                
            # Decode generated text
            description = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            return description.strip()
            
        except Exception as e:
            logger.warning(f"BLIP-2 analysis failed: {e}, falling back to simple analysis")
            return self._simple_frame_analysis(frame)
    
    def _simple_frame_analysis(self, frame: np.ndarray) -> str:
        """
        Simple frame analysis without AI model.
        
        Args:
            frame (np.ndarray): Video frame as numpy array
            
        Returns:
            str: Basic description of the frame
        """
        try:
            height, width = frame.shape[:2]
            
            # Calculate basic statistics
            mean_brightness = np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            
            # Detect dominant colors
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            colors = frame_rgb.reshape(-1, 3)
            dominant_color = np.mean(colors, axis=0)
            
            # Basic scene description
            if mean_brightness < 50:
                brightness = "dark"
            elif mean_brightness < 150:
                brightness = "medium brightness"
            else:
                brightness = "bright"
            
            # Color description
            r, g, b = dominant_color
            if r > g and r > b:
                color_desc = "reddish tones"
            elif g > r and g > b:
                color_desc = "greenish tones"
            elif b > r and b > g:
                color_desc = "bluish tones"
            else:
                color_desc = "neutral tones"
            
            return f"Frame shows a {brightness} scene with {color_desc} (resolution: {width}x{height})"
            
        except Exception as e:
            return f"Video frame at resolution {frame.shape[1]}x{frame.shape[0]}"
            logger.error(error_msg)
            raise VisualAnalysisError(error_msg)
            
    def detect_scene_changes(self, frames: List[np.ndarray], threshold: float = 0.3) -> List[int]:
        """
        Detect scene changes using frame difference calculation.
        
        Args:
            frames (List[np.ndarray]): List of video frames
            threshold (float): Threshold for scene change detection (0.0-1.0)
            
        Returns:
            List[int]: List of frame indices where scene changes occur
            
        Raises:
            VisualAnalysisError: If scene change detection fails
        """
        try:
            if len(frames) < 2:
                return []
                
            scene_changes = []
            
            for i in range(1, len(frames)):
                # Convert frames to grayscale
                prev_gray = cv2.cvtColor(frames[i-1], cv2.COLOR_BGR2GRAY)
                curr_gray = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
                
                # Calculate frame difference
                diff = cv2.absdiff(prev_gray, curr_gray)
                
                # Calculate mean difference
                mean_diff = np.mean(diff) / 255.0  # Normalize to 0-1
                
                # Check if difference exceeds threshold
                if mean_diff > threshold:
                    scene_changes.append(i)
                    
            logger.info(f"Detected {len(scene_changes)} scene changes")
            return scene_changes
            
        except Exception as e:
            error_msg = f"Failed to detect scene changes: {e}"
            logger.error(error_msg)
            raise VisualAnalysisError(error_msg)
            
    def analyze_video(self, video: cv2.VideoCapture, sampling_rate: float = 2.0) -> List[Dict[str, Any]]:
        """
        Analyze entire video and return timestamped descriptions.
        
        Args:
            video (cv2.VideoCapture): OpenCV VideoCapture object
            sampling_rate (float): Frame sampling rate in seconds
            
        Returns:
            List[Dict[str, Any]]: List of frame analyses with timestamps and descriptions
            
        Raises:
            VisualAnalysisError: If video analysis fails
        """
        try:
            # Extract keyframes
            keyframes = self.extract_keyframes(video, sampling_rate)
            
            if not keyframes:
                raise VisualAnalysisError("No keyframes extracted from video")
                
            # Get video properties for timestamp calculation
            fps = video.get(cv2.CAP_PROP_FPS)
            frame_interval = int(fps * sampling_rate)
            
            # Detect scene changes
            scene_changes = self.detect_scene_changes(keyframes)
            
            # Analyze each keyframe
            analyses = []
            for i, frame in enumerate(keyframes):
                try:
                    # Calculate timestamp
                    timestamp = i * sampling_rate
                    frame_number = i * frame_interval
                    
                    # Generate description
                    description = self.analyze_frame(frame)
                    
                    # Check if this is a scene change
                    is_scene_change = i in scene_changes
                    
                    analysis = {
                        'timestamp': timestamp,
                        'frame_number': frame_number,
                        'description': description,
                        'scene_change': is_scene_change
                    }
                    
                    analyses.append(analysis)
                    
                except Exception as e:
                    logger.warning(f"Failed to analyze frame {i}: {e}")
                    # Continue with next frame
                    continue
                    
            logger.info(f"Completed analysis of {len(analyses)} frames")
            return analyses
            
        except Exception as e:
            error_msg = f"Failed to analyze video: {e}"
            logger.error(error_msg)
            raise VisualAnalysisError(error_msg)
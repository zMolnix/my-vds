"""
VideoLoader component for loading and validating video files.

This module provides the VideoLoader class that handles video file validation,
metadata extraction, and loading for the Video Content Analyzer system.
"""

import os
import cv2
import ffmpeg
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class VideoLoadError(Exception):
    """Exception raised when video loading or validation fails."""
    pass


class VideoLoader:
    """
    VideoLoader handles video file validation, metadata extraction, and loading.
    
    This class provides methods to validate video files, extract metadata using
    ffmpeg, and create OpenCV VideoCapture objects for frame processing.
    """
    
    # Supported video formats as specified in requirements
    SUPPORTED_FORMATS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
    
    def __init__(self, video_path: str):
        """
        Initialize VideoLoader with video file path.
        
        Args:
            video_path (str): Path to the video file to be processed
        """
        self.video_path = video_path
        self._video_info: Optional[Dict[str, Any]] = None
        
    def validate(self) -> bool:
        """
        Validate that the video file exists and has a supported format.
        
        Returns:
            bool: True if video file is valid and supported
            
        Raises:
            VideoLoadError: If file doesn't exist or format is unsupported
        """
        # Check if file exists and is accessible
        if not os.path.exists(self.video_path):
            raise VideoLoadError(f"Video file not found: {self.video_path}")
            
        if not os.path.isfile(self.video_path):
            raise VideoLoadError(f"Path is not a file: {self.video_path}")
            
        # Check if file is readable
        try:
            with open(self.video_path, 'rb') as f:
                # Try to read first few bytes to ensure file is accessible
                f.read(1024)
        except (IOError, OSError) as e:
            raise VideoLoadError(f"Cannot read video file: {self.video_path}. Error: {e}")
            
        # Check file extension
        _, ext = os.path.splitext(self.video_path.lower())
        if ext not in self.SUPPORTED_FORMATS:
            supported_list = ', '.join(sorted(self.SUPPORTED_FORMATS))
            raise VideoLoadError(
                f"Unsupported video format: {ext}. "
                f"Supported formats: {supported_list}"
            )
            
        logger.info(f"Video file validation successful: {self.video_path}")
        return True
        
    def get_video_info(self) -> Dict[str, Any]:
        """
        Extract video metadata using ffmpeg-python.
        
        Returns:
            Dict[str, Any]: Dictionary containing video metadata including:
                - duration: Video duration in seconds
                - fps: Frames per second
                - width: Video width in pixels
                - height: Video height in pixels
                - codec: Video codec name
                - bitrate: Video bitrate
                - file_size: File size in bytes
                
        Raises:
            VideoLoadError: If metadata extraction fails
        """
        if self._video_info is not None:
            return self._video_info
            
        try:
            # Use ffmpeg.probe to get video information
            probe = ffmpeg.probe(self.video_path)
            
            # Find video stream
            video_stream = None
            for stream in probe['streams']:
                if stream['codec_type'] == 'video':
                    video_stream = stream
                    break
                    
            if video_stream is None:
                raise VideoLoadError(f"No video stream found in file: {self.video_path}")
                
            # Extract metadata from video stream
            duration = float(probe['format'].get('duration', 0))
            fps = eval(video_stream.get('r_frame_rate', '0/1'))  # Convert fraction to float
            width = int(video_stream.get('width', 0))
            height = int(video_stream.get('height', 0))
            codec = video_stream.get('codec_name', 'unknown')
            
            # Get bitrate (try video stream first, then format)
            bitrate = video_stream.get('bit_rate')
            if bitrate is None:
                bitrate = probe['format'].get('bit_rate')
            bitrate = int(bitrate) if bitrate else 0
            
            # Get file size
            file_size = int(probe['format'].get('size', 0))
            if file_size == 0:
                # Fallback to os.path.getsize if not in metadata
                file_size = os.path.getsize(self.video_path)
                
            self._video_info = {
                'path': self.video_path,
                'duration': duration,
                'fps': fps,
                'width': width,
                'height': height,
                'codec': codec,
                'bitrate': bitrate,
                'file_size': file_size
            }
            
            logger.info(f"Extracted video metadata: {self._video_info}")
            return self._video_info
            
        except ffmpeg.Error as e:
            error_msg = f"FFmpeg error while extracting metadata from {self.video_path}: {e}"
            logger.error(error_msg)
            raise VideoLoadError(error_msg)
        except Exception as e:
            error_msg = f"Unexpected error while extracting metadata from {self.video_path}: {e}"
            logger.error(error_msg)
            raise VideoLoadError(error_msg)
            
    def load(self) -> cv2.VideoCapture:
        """
        Create and return an OpenCV VideoCapture object for the video file.
        
        Returns:
            cv2.VideoCapture: OpenCV VideoCapture object for frame processing
            
        Raises:
            VideoLoadError: If video cannot be loaded by OpenCV
        """
        try:
            # Create VideoCapture object
            cap = cv2.VideoCapture(self.video_path)
            
            # Check if video was opened successfully
            if not cap.isOpened():
                raise VideoLoadError(f"OpenCV failed to open video file: {self.video_path}")
                
            # Verify we can read at least one frame
            ret, frame = cap.read()
            if not ret or frame is None:
                cap.release()
                raise VideoLoadError(f"Cannot read frames from video file: {self.video_path}")
                
            # Reset to beginning
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            
            logger.info(f"Successfully loaded video for processing: {self.video_path}")
            return cap
            
        except cv2.error as e:
            error_msg = f"OpenCV error while loading video {self.video_path}: {e}"
            logger.error(error_msg)
            raise VideoLoadError(error_msg)
        except Exception as e:
            error_msg = f"Unexpected error while loading video {self.video_path}: {e}"
            logger.error(error_msg)
            raise VideoLoadError(error_msg)
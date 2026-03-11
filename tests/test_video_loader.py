"""
Tests for VideoLoader component.

This module contains unit tests for the VideoLoader class to verify
video file validation, metadata extraction, and loading functionality.
"""

import pytest
import os
import tempfile
import cv2
from unittest.mock import patch, MagicMock
from hypothesis import given, strategies as st, assume
from src.video_loader import VideoLoader, VideoLoadError


class TestVideoLoader:
    """Test cases for VideoLoader class."""
    
    def test_init(self):
        """Test VideoLoader initialization."""
        video_path = "test_video.mp4"
        loader = VideoLoader(video_path)
        assert loader.video_path == video_path
        assert loader._video_info is None
        
    def test_validate_nonexistent_file(self):
        """Test validation with non-existent file."""
        loader = VideoLoader("nonexistent_file.mp4")
        with pytest.raises(VideoLoadError, match="Video file not found"):
            loader.validate()
            
    def test_validate_unsupported_format(self):
        """Test validation with unsupported file format."""
        # Create a temporary file with unsupported extension
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
            tmp.write(b"test content")
            tmp_path = tmp.name
            
        try:
            loader = VideoLoader(tmp_path)
            with pytest.raises(VideoLoadError, match="Unsupported video format"):
                loader.validate()
        finally:
            os.unlink(tmp_path)
            
    def test_validate_supported_formats(self):
        """Test validation accepts all supported formats."""
        supported_formats = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
        
        for fmt in supported_formats:
            # Create temporary file with supported extension
            with tempfile.NamedTemporaryFile(suffix=fmt, delete=False) as tmp:
                tmp.write(b"test video content")
                tmp_path = tmp.name
                
            try:
                loader = VideoLoader(tmp_path)
                # Should not raise exception for supported formats
                assert loader.validate() is True
            finally:
                os.unlink(tmp_path)
                
    @patch('ffmpeg.probe')
    def test_get_video_info_success(self, mock_probe):
        """Test successful metadata extraction."""
        # Mock ffmpeg.probe response
        mock_probe.return_value = {
            'streams': [{
                'codec_type': 'video',
                'codec_name': 'h264',
                'width': 1920,
                'height': 1080,
                'r_frame_rate': '30/1',
                'bit_rate': '5000000'
            }],
            'format': {
                'duration': '120.5',
                'bit_rate': '5000000',
                'size': '75000000'
            }
        }
        
        # Create temporary video file
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(b"test video content")
            tmp_path = tmp.name
            
        try:
            loader = VideoLoader(tmp_path)
            video_info = loader.get_video_info()
            
            assert video_info['path'] == tmp_path
            assert video_info['duration'] == 120.5
            assert video_info['fps'] == 30.0
            assert video_info['width'] == 1920
            assert video_info['height'] == 1080
            assert video_info['codec'] == 'h264'
            assert video_info['bitrate'] == 5000000
            assert video_info['file_size'] == 75000000
            
            # Test caching - should return same object
            video_info2 = loader.get_video_info()
            assert video_info is video_info2
            
        finally:
            os.unlink(tmp_path)
            
    @patch('ffmpeg.probe')
    def test_get_video_info_no_video_stream(self, mock_probe):
        """Test metadata extraction with no video stream."""
        mock_probe.return_value = {
            'streams': [{
                'codec_type': 'audio',
                'codec_name': 'aac'
            }],
            'format': {'duration': '120.5'}
        }
        
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(b"test content")
            tmp_path = tmp.name
            
        try:
            loader = VideoLoader(tmp_path)
            with pytest.raises(VideoLoadError, match="No video stream found"):
                loader.get_video_info()
        finally:
            os.unlink(tmp_path)
            
    @patch('cv2.VideoCapture')
    def test_load_success(self, mock_video_capture):
        """Test successful video loading."""
        # Mock VideoCapture
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (True, MagicMock())  # ret=True, frame=mock_frame
        mock_video_capture.return_value = mock_cap
        
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(b"test video content")
            tmp_path = tmp.name
            
        try:
            loader = VideoLoader(tmp_path)
            cap = loader.load()
            
            assert cap is mock_cap
            mock_video_capture.assert_called_once_with(tmp_path)
            mock_cap.isOpened.assert_called_once()
            mock_cap.read.assert_called_once()
            mock_cap.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 0)
            
        finally:
            os.unlink(tmp_path)
            
    @patch('cv2.VideoCapture')
    def test_load_failed_to_open(self, mock_video_capture):
        """Test video loading when OpenCV fails to open file."""
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False
        mock_video_capture.return_value = mock_cap
        
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(b"test content")
            tmp_path = tmp.name
            
        try:
            loader = VideoLoader(tmp_path)
            with pytest.raises(VideoLoadError, match="OpenCV failed to open video file"):
                loader.load()
        finally:
            os.unlink(tmp_path)
            
    @patch('cv2.VideoCapture')
    def test_load_cannot_read_frames(self, mock_video_capture):
        """Test video loading when cannot read frames."""
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (False, None)  # Cannot read frame
        mock_video_capture.return_value = mock_cap
        
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(b"test content")
            tmp_path = tmp.name
            
        try:
            loader = VideoLoader(tmp_path)
            with pytest.raises(VideoLoadError, match="Cannot read frames from video file"):
                loader.load()
                
            # Verify cap.release() was called
            mock_cap.release.assert_called_once()
            
        finally:
            os.unlink(tmp_path)


class TestVideoLoaderProperties:
    """Property-based tests for VideoLoader class."""
    
    @given(
        # Generate various file paths and extensions
        filename=st.text(min_size=1, max_size=50, alphabet=st.characters(
            whitelist_categories=('Lu', 'Ll', 'Nd'), 
            whitelist_characters='._-'
        )),
        extension=st.sampled_from(['.mp4', '.avi', '.mov', '.mkv', '.webm', '.txt', '.jpg', '.pdf', '.exe', ''])
    )
    def test_property_video_file_validation(self, filename, extension):
        """
        Property 1: Video File Validation
        **Validates: Requirements 1.1, 1.2, 1.3**
        
        For any file path with a supported extension (mp4, avi, mov, mkv, webm) 
        that points to an existing accessible file, validation should succeed and return True; 
        for any file path with an unsupported extension or non-existent file, 
        validation should fail with a descriptive error message.
        """
        # Skip empty filenames or those that would create invalid paths
        assume(filename.strip() != '')
        assume(not filename.startswith('.'))
        assume('/' not in filename and '\\' not in filename)
        
        file_path = filename + extension
        loader = VideoLoader(file_path)
        
        supported_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
        
        if extension in supported_extensions:
            # For supported extensions, create a temporary file to test validation
            with tempfile.NamedTemporaryFile(suffix=extension, delete=False) as tmp:
                tmp.write(b"test video content")
                tmp_path = tmp.name
                
            try:
                loader_with_existing_file = VideoLoader(tmp_path)
                # Should succeed for existing files with supported extensions
                result = loader_with_existing_file.validate()
                assert result is True
                
            finally:
                os.unlink(tmp_path)
                
            # Test with non-existent file (should fail even with supported extension)
            with pytest.raises(VideoLoadError) as exc_info:
                loader.validate()
            assert "Video file not found" in str(exc_info.value)
            
        else:
            # For unsupported extensions, even if file exists, should fail
            if extension != '':  # Skip empty extensions as they're handled differently
                with tempfile.NamedTemporaryFile(suffix=extension, delete=False) as tmp:
                    tmp.write(b"test content")
                    tmp_path = tmp.name
                    
                try:
                    loader_with_unsupported = VideoLoader(tmp_path)
                    with pytest.raises(VideoLoadError) as exc_info:
                        loader_with_unsupported.validate()
                    assert "Unsupported video format" in str(exc_info.value)
                    
                finally:
                    os.unlink(tmp_path)
            
            # Test with non-existent file with unsupported extension
            with pytest.raises(VideoLoadError) as exc_info:
                loader.validate()
            # Should fail with "file not found" error (checked first before format)
            assert "Video file not found" in str(exc_info.value)
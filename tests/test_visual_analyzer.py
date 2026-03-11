"""
Tests for VisualAnalyzer component.

This module contains unit tests for the VisualAnalyzer class to verify
visual content analysis, keyframe extraction, and description generation.
"""

import pytest
import numpy as np
import cv2
from unittest.mock import patch, MagicMock, Mock
from src.visual_analyzer import VisualAnalyzer, VisualAnalysisError


class TestVisualAnalyzer:
    """Test cases for VisualAnalyzer class."""
    
    @patch('src.visual_analyzer.Blip2Processor')
    @patch('src.visual_analyzer.Blip2ForConditionalGeneration')
    def test_init_success(self, mock_model_class, mock_processor_class):
        """Test successful VisualAnalyzer initialization."""
        mock_processor = MagicMock()
        mock_model = MagicMock()
        mock_processor_class.from_pretrained.return_value = mock_processor
        mock_model_class.from_pretrained.return_value = mock_model
        
        analyzer = VisualAnalyzer()
        
        assert analyzer.model_name == "Salesforce/blip2-opt-2.7b"
        assert analyzer.device == "cpu"
        assert analyzer.processor is mock_processor
        assert analyzer.model is mock_model
        
        mock_processor_class.from_pretrained.assert_called_once_with("Salesforce/blip2-opt-2.7b")
        mock_model_class.from_pretrained.assert_called_once()
        mock_model.to.assert_called_once_with("cpu")
        
    @patch('src.visual_analyzer.Blip2Processor')
    @patch('src.visual_analyzer.Blip2ForConditionalGeneration')
    def test_init_custom_params(self, mock_model_class, mock_processor_class):
        """Test VisualAnalyzer initialization with custom parameters."""
        mock_processor = MagicMock()
        mock_model = MagicMock()
        mock_processor_class.from_pretrained.return_value = mock_processor
        mock_model_class.from_pretrained.return_value = mock_model
        
        analyzer = VisualAnalyzer(model_name="custom/model", device="cuda")
        
        assert analyzer.model_name == "custom/model"
        assert analyzer.device == "cuda"
        mock_processor_class.from_pretrained.assert_called_once_with("custom/model")
        mock_model.to.assert_called_once_with("cuda")
        
    @patch('src.visual_analyzer.Blip2Processor')
    @patch('src.visual_analyzer.Blip2ForConditionalGeneration')
    def test_init_model_load_failure(self, mock_model_class, mock_processor_class):
        """Test VisualAnalyzer initialization failure."""
        mock_processor_class.from_pretrained.side_effect = Exception("Model not found")
        
        with pytest.raises(VisualAnalysisError, match="Failed to load BLIP-2 model"):
            VisualAnalyzer()
            
    def test_extract_keyframes_success(self):
        """Test successful keyframe extraction."""
        # Create mock video capture
        mock_video = MagicMock()
        mock_video.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FPS: 30.0,
            cv2.CAP_PROP_FRAME_COUNT: 300
        }[prop]
        
        # Create mock frames
        mock_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_video.read.return_value = (True, mock_frame)
        
        # Create analyzer with mocked model loading
        with patch('src.visual_analyzer.Blip2Processor'), \
             patch('src.visual_analyzer.Blip2ForConditionalGeneration'):
            analyzer = VisualAnalyzer()
            
        # Test keyframe extraction
        keyframes = analyzer.extract_keyframes(mock_video, interval_seconds=2.0)
        
        # Should extract frames every 60 frames (30 fps * 2 seconds)
        # With 300 total frames, should get 5 keyframes (0, 60, 120, 180, 240)
        assert len(keyframes) == 5
        assert all(isinstance(frame, np.ndarray) for frame in keyframes)
        
        # Verify video operations
        mock_video.set.assert_called()  # Should set frame positions
        
    def test_extract_keyframes_invalid_fps(self):
        """Test keyframe extraction with invalid FPS."""
        mock_video = MagicMock()
        mock_video.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FPS: 0.0,  # Invalid FPS
            cv2.CAP_PROP_FRAME_COUNT: 100
        }[prop]
        
        with patch('src.visual_analyzer.Blip2Processor'), \
             patch('src.visual_analyzer.Blip2ForConditionalGeneration'):
            analyzer = VisualAnalyzer()
            
        with pytest.raises(VisualAnalysisError, match="Invalid video FPS"):
            analyzer.extract_keyframes(mock_video)
            
    def test_extract_keyframes_read_failure(self):
        """Test keyframe extraction when frame reading fails."""
        mock_video = MagicMock()
        mock_video.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FPS: 30.0,
            cv2.CAP_PROP_FRAME_COUNT: 100
        }[prop]
        mock_video.read.return_value = (False, None)  # Read failure
        
        with patch('src.visual_analyzer.Blip2Processor'), \
             patch('src.visual_analyzer.Blip2ForConditionalGeneration'):
            analyzer = VisualAnalyzer()
            
        keyframes = analyzer.extract_keyframes(mock_video)
        assert len(keyframes) == 0  # Should return empty list
        
    @patch('cv2.cvtColor')
    @patch('src.visual_analyzer.Image')
    def test_analyze_frame_success(self, mock_image_class, mock_cvtcolor):
        """Test successful frame analysis."""
        # Mock dependencies
        mock_pil_image = MagicMock()
        mock_image_class.fromarray.return_value = mock_pil_image
        mock_cvtcolor.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Mock model components
        mock_processor = MagicMock()
        mock_model = MagicMock()
        mock_inputs = MagicMock()
        mock_inputs.to.return_value = mock_inputs
        mock_processor.return_value = mock_inputs
        mock_processor.batch_decode.return_value = ["A beautiful landscape"]
        
        mock_generated_ids = MagicMock()
        mock_model.generate.return_value = mock_generated_ids
        
        with patch('src.visual_analyzer.Blip2Processor') as mock_proc_class, \
             patch('src.visual_analyzer.Blip2ForConditionalGeneration') as mock_model_class:
            mock_proc_class.from_pretrained.return_value = mock_processor
            mock_model_class.from_pretrained.return_value = mock_model
            
            analyzer = VisualAnalyzer()
            
        # Test frame analysis
        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        description = analyzer.analyze_frame(test_frame)
        
        assert description == "A beautiful landscape"
        mock_cvtcolor.assert_called_once_with(test_frame, cv2.COLOR_BGR2RGB)
        mock_processor.assert_called_once()
        mock_model.generate.assert_called_once()
        
    def test_detect_scene_changes_success(self):
        """Test successful scene change detection."""
        with patch('src.visual_analyzer.Blip2Processor'), \
             patch('src.visual_analyzer.Blip2ForConditionalGeneration'):
            analyzer = VisualAnalyzer()
            
        # Create test frames with different content
        frame1 = np.zeros((100, 100, 3), dtype=np.uint8)  # Black frame
        frame2 = np.ones((100, 100, 3), dtype=np.uint8) * 255  # White frame
        frame3 = np.ones((100, 100, 3), dtype=np.uint8) * 128  # Gray frame
        
        frames = [frame1, frame2, frame3]
        
        with patch('cv2.cvtColor') as mock_cvtcolor, \
             patch('cv2.absdiff') as mock_absdiff, \
             patch('numpy.mean') as mock_mean:
            
            # Mock grayscale conversion
            mock_cvtcolor.side_effect = lambda img, code: img[:,:,0]  # Return first channel
            
            # Mock frame differences - high difference between frame1->frame2, low for frame2->frame3
            mock_absdiff.side_effect = [
                np.ones((100, 100), dtype=np.uint8) * 255,  # High difference
                np.ones((100, 100), dtype=np.uint8) * 50    # Low difference
            ]
            
            # Mock mean calculations
            mock_mean.side_effect = [200.0, 30.0]  # High then low difference
            
            scene_changes = analyzer.detect_scene_changes(frames, threshold=0.3)
            
            # Should detect scene change at frame 1 (high difference)
            assert scene_changes == [1]
            
    def test_detect_scene_changes_empty_frames(self):
        """Test scene change detection with insufficient frames."""
        with patch('src.visual_analyzer.Blip2Processor'), \
             patch('src.visual_analyzer.Blip2ForConditionalGeneration'):
            analyzer = VisualAnalyzer()
            
        # Test with empty list
        scene_changes = analyzer.detect_scene_changes([])
        assert scene_changes == []
        
        # Test with single frame
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        scene_changes = analyzer.detect_scene_changes([frame])
        assert scene_changes == []
        
    def test_analyze_video_success(self):
        """Test successful video analysis."""
        with patch('src.visual_analyzer.Blip2Processor'), \
             patch('src.visual_analyzer.Blip2ForConditionalGeneration'):
            analyzer = VisualAnalyzer()
            
        # Mock video capture
        mock_video = MagicMock()
        mock_video.get.return_value = 30.0  # FPS
        
        # Mock keyframes
        mock_frames = [
            np.zeros((100, 100, 3), dtype=np.uint8),
            np.ones((100, 100, 3), dtype=np.uint8) * 255
        ]
        
        with patch.object(analyzer, 'extract_keyframes') as mock_extract, \
             patch.object(analyzer, 'detect_scene_changes') as mock_detect, \
             patch.object(analyzer, 'analyze_frame') as mock_analyze:
            
            mock_extract.return_value = mock_frames
            mock_detect.return_value = [1]  # Scene change at frame 1
            mock_analyze.side_effect = ["First frame description", "Second frame description"]
            
            analyses = analyzer.analyze_video(mock_video, sampling_rate=2.0)
            
            assert len(analyses) == 2
            
            # Check first frame analysis
            assert analyses[0]['timestamp'] == 0.0
            assert analyses[0]['frame_number'] == 0
            assert analyses[0]['description'] == "First frame description"
            assert analyses[0]['scene_change'] is False
            
            # Check second frame analysis
            assert analyses[1]['timestamp'] == 2.0
            assert analyses[1]['frame_number'] == 60  # 30 fps * 2 seconds
            assert analyses[1]['description'] == "Second frame description"
            assert analyses[1]['scene_change'] is True
            
    def test_analyze_video_no_keyframes(self):
        """Test video analysis when no keyframes are extracted."""
        with patch('src.visual_analyzer.Blip2Processor'), \
             patch('src.visual_analyzer.Blip2ForConditionalGeneration'):
            analyzer = VisualAnalyzer()
            
        mock_video = MagicMock()
        
        with patch.object(analyzer, 'extract_keyframes') as mock_extract:
            mock_extract.return_value = []  # No keyframes
            
            with pytest.raises(VisualAnalysisError, match="No keyframes extracted from video"):
                analyzer.analyze_video(mock_video)
                
    def test_analyze_video_frame_analysis_failure(self):
        """Test video analysis when individual frame analysis fails."""
        with patch('src.visual_analyzer.Blip2Processor'), \
             patch('src.visual_analyzer.Blip2ForConditionalGeneration'):
            analyzer = VisualAnalyzer()
            
        mock_video = MagicMock()
        mock_video.get.return_value = 30.0
        
        mock_frames = [
            np.zeros((100, 100, 3), dtype=np.uint8),
            np.ones((100, 100, 3), dtype=np.uint8) * 255
        ]
        
        with patch.object(analyzer, 'extract_keyframes') as mock_extract, \
             patch.object(analyzer, 'detect_scene_changes') as mock_detect, \
             patch.object(analyzer, 'analyze_frame') as mock_analyze:
            
            mock_extract.return_value = mock_frames
            mock_detect.return_value = []
            # First frame succeeds, second fails
            mock_analyze.side_effect = ["Success", Exception("Analysis failed")]
            
            analyses = analyzer.analyze_video(mock_video)
            
            # Should only return successful analysis
            assert len(analyses) == 1
            assert analyses[0]['description'] == "Success"
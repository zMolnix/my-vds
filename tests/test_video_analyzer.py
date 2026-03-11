"""
Tests for VideoAnalyzer orchestrator.

This module contains unit tests for the VideoAnalyzer class to verify
the complete video analysis pipeline and component integration.
"""

import pytest
import os
import tempfile
from unittest.mock import patch, MagicMock, mock_open
from datetime import datetime

from src.video_analyzer import VideoAnalyzer, VideoAnalysisError
from src.data_models import VideoInfo, FrameAnalysis, AudioTranscription, AnalysisReport


class TestVideoAnalyzer:
    """Test cases for VideoAnalyzer class."""
    
    @patch.dict(os.environ, {}, clear=True)
    @patch('src.video_analyzer.VisualAnalyzer')
    @patch('src.video_analyzer.AudioAnalyzer')
    def test_init_default_config(self, mock_audio_analyzer, mock_visual_analyzer):
        """Test VideoAnalyzer initialization with default configuration."""
        mock_visual_analyzer.return_value = MagicMock()
        mock_audio_analyzer.return_value = MagicMock()
        
        analyzer = VideoAnalyzer()
        
        assert analyzer.config is not None
        assert 'video' in analyzer.config
        assert 'visual' in analyzer.config
        assert 'audio' in analyzer.config
        assert analyzer.components['visual'] is not None
        assert analyzer.components['audio'] is not None
        assert analyzer.components['summarizer'] is None  # No API key
        
    @patch.dict(os.environ, {'OPENAI_API_KEY': 'test_key'})
    @patch('src.video_analyzer.ContentSummarizer')
    @patch('src.video_analyzer.VisualAnalyzer')
    @patch('src.video_analyzer.AudioAnalyzer')
    def test_init_with_api_key(self, mock_audio_analyzer, mock_visual_analyzer, mock_summarizer):
        """Test VideoAnalyzer initialization with OpenAI API key."""
        mock_visual_analyzer.return_value = MagicMock()
        mock_audio_analyzer.return_value = MagicMock()
        mock_summarizer.return_value = MagicMock()
        
        analyzer = VideoAnalyzer()
        
        assert analyzer.components['summarizer'] is not None
        mock_summarizer.assert_called_once_with(api_key='test_key', model='gpt-4')
        
    @patch('src.video_analyzer.VisualAnalyzer')
    @patch('src.video_analyzer.AudioAnalyzer')
    def test_init_custom_config(self, mock_audio_analyzer, mock_visual_analyzer):
        """Test VideoAnalyzer initialization with custom configuration."""
        mock_visual_analyzer.return_value = MagicMock()
        mock_audio_analyzer.return_value = MagicMock()
        
        custom_config = {
            'visual': {
                'model': 'custom/model',
                'device': 'cuda'
            },
            'audio': {
                'whisper_model': 'large',
                'device': 'cuda'
            }
        }
        
        analyzer = VideoAnalyzer(config=custom_config)
        
        mock_visual_analyzer.assert_called_once_with(model_name='custom/model', device='cuda')
        mock_audio_analyzer.assert_called_once_with(model_size='large', device='cuda')
        
    @patch('src.video_analyzer.yaml.safe_load')
    @patch('builtins.open', new_callable=mock_open, read_data='visual:\n  model: file_model')
    @patch('os.path.exists')
    @patch('src.video_analyzer.VisualAnalyzer')
    @patch('src.video_analyzer.AudioAnalyzer')
    def test_load_config_from_file(self, mock_audio_analyzer, mock_visual_analyzer, 
                                  mock_exists, mock_file, mock_yaml):
        """Test loading configuration from file."""
        mock_exists.return_value = True
        mock_yaml.return_value = {'visual': {'model': 'file_model'}}
        mock_visual_analyzer.return_value = MagicMock()
        mock_audio_analyzer.return_value = MagicMock()
        
        analyzer = VideoAnalyzer()
        
        assert analyzer.config['visual']['model'] == 'file_model'
        mock_file.assert_called_once_with('config/config.yaml', 'r', encoding='utf-8')
        
    @patch('src.video_analyzer.VisualAnalyzer')
    def test_init_component_failure(self, mock_visual_analyzer):
        """Test VideoAnalyzer initialization with component failure."""
        mock_visual_analyzer.side_effect = Exception("Model loading failed")
        
        with pytest.raises(VideoAnalysisError, match="Failed to initialize components"):
            VideoAnalyzer()
            
    def test_deep_merge(self):
        """Test deep merge functionality."""
        analyzer = VideoAnalyzer.__new__(VideoAnalyzer)  # Create without __init__
        
        base = {
            'a': 1,
            'b': {
                'c': 2,
                'd': 3
            }
        }
        
        update = {
            'b': {
                'd': 4,
                'e': 5
            },
            'f': 6
        }
        
        analyzer._deep_merge(base, update)
        
        assert base['a'] == 1
        assert base['b']['c'] == 2
        assert base['b']['d'] == 4  # Updated
        assert base['b']['e'] == 5  # Added
        assert base['f'] == 6  # Added
        
    @patch('src.video_analyzer.VideoLoader')
    @patch('src.video_analyzer.MetadataExtractor')
    @patch('src.video_analyzer.tqdm')
    @patch('src.video_analyzer.VisualAnalyzer')
    @patch('src.video_analyzer.AudioAnalyzer')
    def test_analyze_success(self, mock_audio_analyzer, mock_visual_analyzer, 
                           mock_tqdm, mock_metadata_extractor, mock_video_loader):
        """Test successful video analysis."""
        # Mock progress bar
        mock_progress = MagicMock()
        mock_tqdm.return_value = mock_progress
        
        # Mock video loader
        mock_loader_instance = MagicMock()
        mock_video_loader.return_value = mock_loader_instance
        mock_loader_instance.get_video_info.return_value = {
            'path': 'test.mp4',
            'duration': 60.0,
            'fps': 30.0,
            'width': 1920,
            'height': 1080,
            'codec': 'h264',
            'bitrate': 5000000,
            'file_size': 50000000
        }
        mock_video_capture = MagicMock()
        mock_loader_instance.load.return_value = mock_video_capture
        
        # Mock visual analyzer
        mock_visual_instance = MagicMock()
        mock_visual_analyzer.return_value = mock_visual_instance
        mock_visual_instance.analyze_video.return_value = [
            {
                'timestamp': 0.0,
                'frame_number': 0,
                'description': 'Test frame',
                'scene_change': False
            }
        ]
        
        # Mock audio analyzer
        mock_audio_instance = MagicMock()
        mock_audio_analyzer.return_value = mock_audio_instance
        mock_audio_instance.analyze_audio.return_value = {
            'has_speech': True,
            'detected_language': 'en',
            'transcription': {
                'text': 'Hello world',
                'language': 'en',
                'segments': [
                    {
                        'start': 0.0,
                        'end': 5.0,
                        'text': 'Hello world',
                        'language': 'en'
                    }
                ]
            }
        }
        
        # Mock metadata extractor
        mock_metadata_instance = MagicMock()
        mock_metadata_extractor.return_value = mock_metadata_instance
        mock_metadata_instance.extract_metadata.return_value = {
            'extraction_successful': True,
            'technical': {'duration': 60.0}
        }
        
        # Mock file operations
        with patch('builtins.open', mock_open()) as mock_file, \
             patch('os.path.exists', return_value=False):
            
            analyzer = VideoAnalyzer()
            result_path = analyzer.analyze('test.mp4')
            
            assert result_path.endswith('.txt')
            mock_loader_instance.validate.assert_called_once()
            mock_visual_instance.analyze_video.assert_called_once()
            mock_audio_instance.analyze_audio.assert_called_once_with('test.mp4')
            mock_video_capture.release.assert_called_once()
            
    @patch('src.video_analyzer.VideoLoader')
    @patch('src.video_analyzer.tqdm')
    @patch('src.video_analyzer.VisualAnalyzer')
    @patch('src.video_analyzer.AudioAnalyzer')
    def test_analyze_video_load_failure(self, mock_audio_analyzer, mock_visual_analyzer, 
                                       mock_tqdm, mock_video_loader):
        """Test video analysis with video loading failure."""
        mock_progress = MagicMock()
        mock_tqdm.return_value = mock_progress
        
        mock_loader_instance = MagicMock()
        mock_video_loader.return_value = mock_loader_instance
        mock_loader_instance.validate.side_effect = Exception("File not found")
        
        mock_visual_analyzer.return_value = MagicMock()
        mock_audio_analyzer.return_value = MagicMock()
        
        analyzer = VideoAnalyzer()
        
        with pytest.raises(VideoAnalysisError, match="Video analysis failed"):
            analyzer.analyze('nonexistent.mp4')
            
    @patch('src.video_analyzer.VideoLoader')
    @patch('src.video_analyzer.MetadataExtractor')
    @patch('src.video_analyzer.tqdm')
    @patch('src.video_analyzer.VisualAnalyzer')
    @patch('src.video_analyzer.AudioAnalyzer')
    def test_analyze_component_failures(self, mock_audio_analyzer, mock_visual_analyzer, 
                                       mock_tqdm, mock_metadata_extractor, mock_video_loader):
        """Test video analysis with component failures (should continue gracefully)."""
        # Mock progress bar
        mock_progress = MagicMock()
        mock_tqdm.return_value = mock_progress
        
        # Mock video loader (success)
        mock_loader_instance = MagicMock()
        mock_video_loader.return_value = mock_loader_instance
        mock_loader_instance.get_video_info.return_value = {
            'path': 'test.mp4', 'duration': 60.0, 'fps': 30.0,
            'width': 1920, 'height': 1080, 'codec': 'h264',
            'bitrate': 5000000, 'file_size': 50000000
        }
        mock_video_capture = MagicMock()
        mock_loader_instance.load.return_value = mock_video_capture
        
        # Mock visual analyzer (failure)
        mock_visual_instance = MagicMock()
        mock_visual_analyzer.return_value = mock_visual_instance
        mock_visual_instance.analyze_video.side_effect = Exception("Visual analysis failed")
        
        # Mock audio analyzer (failure)
        mock_audio_instance = MagicMock()
        mock_audio_analyzer.return_value = mock_audio_instance
        mock_audio_instance.analyze_audio.side_effect = Exception("Audio analysis failed")
        
        # Mock metadata extractor (failure)
        mock_metadata_instance = MagicMock()
        mock_metadata_extractor.return_value = mock_metadata_instance
        mock_metadata_instance.extract_metadata.side_effect = Exception("Metadata extraction failed")
        
        # Mock file operations
        with patch('builtins.open', mock_open()) as mock_file, \
             patch('os.path.exists', return_value=False):
            
            analyzer = VideoAnalyzer()
            result_path = analyzer.analyze('test.mp4')
            
            # Should complete despite component failures
            assert result_path.endswith('.txt')
            mock_video_capture.release.assert_called_once()
            
    def test_get_sampling_rate(self):
        """Test frame sampling rate calculation."""
        config = {
            'video': {'frame_sampling_rate': 2.0}
        }
        
        analyzer = VideoAnalyzer.__new__(VideoAnalyzer)
        analyzer.config = config
        
        # Quick mode
        assert analyzer._get_sampling_rate(detailed=False) == 2.0
        
        # Detailed mode (half the interval = double the rate)
        assert analyzer._get_sampling_rate(detailed=True) == 1.0
        
    @patch('builtins.open', new_callable=mock_open)
    @patch('os.path.exists')
    def test_save_report(self, mock_exists, mock_file):
        """Test report saving."""
        mock_exists.return_value = False
        
        # Create test report
        video_info = VideoInfo(
            path='test.mp4', duration=60.0, fps=30.0,
            width=1920, height=1080, codec='h264',
            bitrate=5000000, file_size=50000000
        )
        
        report = AnalysisReport(video_info=video_info)
        
        analyzer = VideoAnalyzer.__new__(VideoAnalyzer)
        analyzer.config = {'output': {'encoding': 'utf-8', 'overwrite': False}}
        
        analyzer.save_report(report, 'test_report.txt')
        
        mock_file.assert_called_once_with('test_report.txt', 'w', encoding='utf-8')
        
    @patch('os.path.exists')
    def test_handle_file_conflicts_overwrite(self, mock_exists):
        """Test file conflict handling with overwrite enabled."""
        mock_exists.return_value = True
        
        analyzer = VideoAnalyzer.__new__(VideoAnalyzer)
        analyzer.config = {'output': {'overwrite': True}}
        
        result = analyzer._handle_file_conflicts('test.txt')
        assert result == 'test.txt'
        
    @patch('os.path.exists')
    def test_handle_file_conflicts_unique_name(self, mock_exists):
        """Test file conflict handling with unique name generation."""
        # File exists, but _1 and _2 also exist, _3 is free
        mock_exists.side_effect = lambda path: path in ['test.txt', 'test_1.txt', 'test_2.txt']
        
        analyzer = VideoAnalyzer.__new__(VideoAnalyzer)
        analyzer.config = {'output': {'overwrite': False}}
        
        result = analyzer._handle_file_conflicts('test.txt')
        assert result == 'test_3.txt'
        
    @patch('src.video_analyzer.VisualAnalyzer')
    @patch('src.video_analyzer.AudioAnalyzer')
    def test_get_analysis_stats(self, mock_audio_analyzer, mock_visual_analyzer):
        """Test analysis statistics retrieval."""
        mock_visual_analyzer.return_value = MagicMock()
        mock_audio_analyzer.return_value = MagicMock()
        
        analyzer = VideoAnalyzer()
        stats = analyzer.get_analysis_stats()
        
        assert 'config' in stats
        assert 'components_initialized' in stats
        assert 'visual_model' in stats
        assert 'audio_model' in stats
        assert 'summarization_available' in stats
        assert 'supported_formats' in stats
        
        assert 'visual' in stats['components_initialized']
        assert 'audio' in stats['components_initialized']
        assert stats['summarization_available'] is False  # No API key in test
        
    @patch('builtins.open', new_callable=mock_open)
    @patch('os.path.exists')
    def test_save_report_failure(self, mock_exists, mock_file):
        """Test report saving failure."""
        mock_exists.return_value = False
        mock_file.side_effect = IOError("Permission denied")
        
        video_info = VideoInfo(
            path='test.mp4', duration=60.0, fps=30.0,
            width=1920, height=1080, codec='h264',
            bitrate=5000000, file_size=50000000
        )
        
        report = AnalysisReport(video_info=video_info)
        
        analyzer = VideoAnalyzer.__new__(VideoAnalyzer)
        analyzer.config = {'output': {'encoding': 'utf-8', 'overwrite': False}}
        
        with pytest.raises(VideoAnalysisError, match="Failed to save report"):
            analyzer.save_report(report, 'test_report.txt')
            
    @patch.dict(os.environ, {'OPENAI_API_KEY': 'test_key'})
    @patch('src.video_analyzer.VideoLoader')
    @patch('src.video_analyzer.MetadataExtractor')
    @patch('src.video_analyzer.ContentSummarizer')
    @patch('src.video_analyzer.tqdm')
    @patch('src.video_analyzer.VisualAnalyzer')
    @patch('src.video_analyzer.AudioAnalyzer')
    def test_analyze_with_summarization(self, mock_audio_analyzer, mock_visual_analyzer, 
                                       mock_tqdm, mock_summarizer, mock_metadata_extractor, 
                                       mock_video_loader):
        """Test video analysis with summarization enabled."""
        # Mock all components for successful analysis with summarization
        mock_progress = MagicMock()
        mock_tqdm.return_value = mock_progress
        
        # Mock video loader
        mock_loader_instance = MagicMock()
        mock_video_loader.return_value = mock_loader_instance
        mock_loader_instance.get_video_info.return_value = {
            'path': 'test.mp4', 'duration': 60.0, 'fps': 30.0,
            'width': 1920, 'height': 1080, 'codec': 'h264',
            'bitrate': 5000000, 'file_size': 50000000
        }
        mock_video_capture = MagicMock()
        mock_loader_instance.load.return_value = mock_video_capture
        
        # Mock visual analyzer
        mock_visual_instance = MagicMock()
        mock_visual_analyzer.return_value = mock_visual_instance
        mock_visual_instance.analyze_video.return_value = [
            {'timestamp': 0.0, 'frame_number': 0, 'description': 'Test frame', 'scene_change': False}
        ]
        
        # Mock audio analyzer
        mock_audio_instance = MagicMock()
        mock_audio_analyzer.return_value = mock_audio_instance
        mock_audio_instance.analyze_audio.return_value = {
            'has_speech': True,
            'transcription': {
                'text': 'Hello world',
                'language': 'en',
                'segments': [{'start': 0.0, 'end': 5.0, 'text': 'Hello world'}]
            }
        }
        
        # Mock metadata extractor
        mock_metadata_instance = MagicMock()
        mock_metadata_extractor.return_value = mock_metadata_instance
        mock_metadata_instance.extract_metadata.return_value = {'extraction_successful': True}
        
        # Mock summarizer
        mock_summarizer_instance = MagicMock()
        mock_summarizer.return_value = mock_summarizer_instance
        mock_summarizer_instance.summarize.return_value = "Test summary"
        mock_summarizer_instance.generate_timeline.return_value = "Test timeline"
        mock_summarizer_instance.extract_key_points.return_value = ["Point 1", "Point 2"]
        
        # Mock file operations
        with patch('builtins.open', mock_open()) as mock_file, \
             patch('os.path.exists', return_value=False):
            
            analyzer = VideoAnalyzer()
            result_path = analyzer.analyze('test.mp4')
            
            assert result_path.endswith('.txt')
            mock_summarizer_instance.summarize.assert_called_once()
            mock_summarizer_instance.generate_timeline.assert_called_once()
            mock_summarizer_instance.extract_key_points.assert_called_once()
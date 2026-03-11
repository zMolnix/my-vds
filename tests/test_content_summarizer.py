"""
Tests for ContentSummarizer component.

This module contains unit tests for the ContentSummarizer class to verify
content summarization, timeline generation, and key point extraction functionality.
"""

import pytest
import time
from unittest.mock import patch, MagicMock
from src.content_summarizer import ContentSummarizer, ContentSummarizationError


class TestContentSummarizer:
    """Test cases for ContentSummarizer class."""
    
    @patch('src.content_summarizer.OpenAI')
    def test_init_success(self, mock_openai_class):
        """Test successful ContentSummarizer initialization."""
        mock_client = MagicMock()
        mock_openai_class.return_value = mock_client
        
        summarizer = ContentSummarizer("test_api_key")
        
        assert summarizer.api_key == "test_api_key"
        assert summarizer.model == "gpt-4"
        assert summarizer.max_retries == 3
        assert summarizer.client is mock_client
        
        mock_openai_class.assert_called_once_with(api_key="test_api_key")
        
    @patch('src.content_summarizer.OpenAI')
    def test_init_custom_params(self, mock_openai_class):
        """Test ContentSummarizer initialization with custom parameters."""
        mock_client = MagicMock()
        mock_openai_class.return_value = mock_client
        
        summarizer = ContentSummarizer("test_key", model="gpt-3.5-turbo", max_retries=5)
        
        assert summarizer.model == "gpt-3.5-turbo"
        assert summarizer.max_retries == 5
        
    @patch('src.content_summarizer.OpenAI')
    def test_init_client_failure(self, mock_openai_class):
        """Test ContentSummarizer initialization failure."""
        mock_openai_class.side_effect = Exception("API key invalid")
        
        with pytest.raises(ContentSummarizationError, match="Failed to initialize OpenAI client"):
            ContentSummarizer("invalid_key")
            
    @patch('src.content_summarizer.OpenAI')
    def test_make_api_call_success(self, mock_openai_class):
        """Test successful API call."""
        # Mock OpenAI client and response
        mock_client = MagicMock()
        mock_openai_class.return_value = mock_client
        
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "Generated summary text"
        mock_client.chat.completions.create.return_value = mock_response
        
        summarizer = ContentSummarizer("test_key")
        
        messages = [{"role": "user", "content": "Test prompt"}]
        result = summarizer._make_api_call(messages)
        
        assert result == "Generated summary text"
        mock_client.chat.completions.create.assert_called_once_with(
            model="gpt-4",
            messages=messages,
            max_tokens=2000,
            temperature=0.7
        )
        
    @patch('src.content_summarizer.OpenAI')
    @patch('src.content_summarizer.time.sleep')
    def test_make_api_call_retry_success(self, mock_sleep, mock_openai_class):
        """Test API call with retry logic - success on second attempt."""
        mock_client = MagicMock()
        mock_openai_class.return_value = mock_client
        
        # First call fails, second succeeds
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "Success on retry"
        
        mock_client.chat.completions.create.side_effect = [
            Exception("Rate limit exceeded"),
            mock_response
        ]
        
        summarizer = ContentSummarizer("test_key")
        
        messages = [{"role": "user", "content": "Test prompt"}]
        result = summarizer._make_api_call(messages)
        
        assert result == "Success on retry"
        assert mock_client.chat.completions.create.call_count == 2
        mock_sleep.assert_called_once_with(1)  # 2^0 = 1 second wait
        
    @patch('src.content_summarizer.OpenAI')
    @patch('src.content_summarizer.time.sleep')
    def test_make_api_call_max_retries_exceeded(self, mock_sleep, mock_openai_class):
        """Test API call failure after max retries."""
        mock_client = MagicMock()
        mock_openai_class.return_value = mock_client
        
        mock_client.chat.completions.create.side_effect = Exception("Persistent error")
        
        summarizer = ContentSummarizer("test_key", max_retries=2)
        
        messages = [{"role": "user", "content": "Test prompt"}]
        
        with pytest.raises(ContentSummarizationError, match="OpenAI API call failed after 2 attempts"):
            summarizer._make_api_call(messages)
            
        assert mock_client.chat.completions.create.call_count == 2
        assert mock_sleep.call_count == 1  # Only sleep between retries, not after last failure
        
    @patch.object(ContentSummarizer, '_make_api_call')
    @patch('src.content_summarizer.OpenAI')
    def test_summarize_success(self, mock_openai_class, mock_api_call):
        """Test successful content summarization."""
        mock_openai_class.return_value = MagicMock()
        mock_api_call.return_value = "This is a comprehensive summary of the video content."
        
        summarizer = ContentSummarizer("test_key")
        
        # Sample input data
        visual_data = [
            {
                'timestamp': 0.0,
                'description': 'A person speaking to camera',
                'scene_change': False
            },
            {
                'timestamp': 30.0,
                'description': 'Showing a presentation slide',
                'scene_change': True
            }
        ]
        
        audio_data = {
            'has_speech': True,
            'transcription': {
                'text': 'Hello everyone, welcome to this presentation.',
                'language': 'en',
                'segments': [
                    {
                        'start': 0.0,
                        'end': 5.0,
                        'text': 'Hello everyone, welcome to this presentation.'
                    }
                ]
            }
        }
        
        metadata = {
            'extraction_successful': True,
            'technical': {
                'duration': 60.0,
                'format_name': 'mp4'
            },
            'embedded': {
                'title': 'Test Video',
                'has_embedded_metadata': True
            }
        }
        
        result = summarizer.summarize(visual_data, audio_data, metadata)
        
        assert result == "This is a comprehensive summary of the video content."
        mock_api_call.assert_called_once()
        
        # Verify the call was made with proper messages
        call_args = mock_api_call.call_args
        messages = call_args[0][0]
        assert len(messages) == 2
        assert messages[0]['role'] == 'system'
        assert messages[1]['role'] == 'user'
        assert 'comprehensive summary' in messages[1]['content']
        
    @patch.object(ContentSummarizer, '_make_api_call')
    @patch('src.content_summarizer.OpenAI')
    def test_generate_timeline_success(self, mock_openai_class, mock_api_call):
        """Test successful timeline generation."""
        mock_openai_class.return_value = MagicMock()
        mock_api_call.return_value = "[00:00] - Video starts with introduction\\n[00:30] - Presenter shows slides"
        
        summarizer = ContentSummarizer("test_key")
        
        visual_data = [
            {
                'timestamp': 0.0,
                'description': 'Person speaking',
                'scene_change': False
            },
            {
                'timestamp': 30.0,
                'description': 'Presentation slide',
                'scene_change': True
            }
        ]
        
        audio_data = {
            'transcription': {
                'segments': [
                    {
                        'start': 0.0,
                        'end': 10.0,
                        'text': 'Welcome to the presentation'
                    }
                ]
            }
        }
        
        result = summarizer.generate_timeline(visual_data, audio_data)
        
        assert "[00:00]" in result
        assert "[00:30]" in result
        mock_api_call.assert_called_once()
        
    @patch.object(ContentSummarizer, '_make_api_call')
    @patch('src.content_summarizer.OpenAI')
    def test_extract_key_points_success(self, mock_openai_class, mock_api_call):
        """Test successful key points extraction."""
        mock_openai_class.return_value = MagicMock()
        mock_api_call.return_value = "- Main topic is video analysis\n- Uses AI for content understanding\n- Demonstrates practical applications"
        
        summarizer = ContentSummarizer("test_key")
        
        summary = "This video discusses video analysis using AI technology and shows practical applications."
        
        result = summarizer.extract_key_points(summary)
        
        assert len(result) == 3
        assert "Main topic is video analysis" in result
        assert "Uses AI for content understanding" in result
        assert "Demonstrates practical applications" in result
        
        mock_api_call.assert_called_once()
        
    @patch.object(ContentSummarizer, '_make_api_call')
    @patch('src.content_summarizer.OpenAI')
    def test_extract_key_points_no_bullets(self, mock_openai_class, mock_api_call):
        """Test key points extraction when response doesn't use bullet points."""
        mock_openai_class.return_value = MagicMock()
        mock_api_call.return_value = "The main topic is video analysis using AI technology"
        
        summarizer = ContentSummarizer("test_key")
        
        summary = "This video discusses video analysis."
        result = summarizer.extract_key_points(summary)
        
        assert len(result) == 1
        assert result[0] == "The main topic is video analysis using AI technology"
        
    def test_format_timestamp(self):
        """Test timestamp formatting."""
        summarizer = ContentSummarizer.__new__(ContentSummarizer)  # Create without __init__
        
        assert summarizer._format_timestamp(0) == "00:00"
        assert summarizer._format_timestamp(65) == "01:05"
        assert summarizer._format_timestamp(125.7) == "02:05"
        assert summarizer._format_timestamp(3661) == "61:01"
        
    @patch('src.content_summarizer.OpenAI')
    def test_prepare_context_complete_data(self, mock_openai_class):
        """Test context preparation with complete data."""
        mock_openai_class.return_value = MagicMock()
        summarizer = ContentSummarizer("test_key")
        
        visual_data = [
            {
                'timestamp': 0.0,
                'description': 'Person speaking',
                'scene_change': False
            },
            {
                'timestamp': 30.0,
                'description': 'Slide presentation',
                'scene_change': True
            }
        ]
        
        audio_data = {
            'has_speech': True,
            'transcription': {
                'text': 'Welcome to the presentation',
                'language': 'en',
                'segments': [
                    {
                        'start': 0.0,
                        'end': 5.0,
                        'text': 'Welcome to the presentation'
                    }
                ]
            }
        }
        
        metadata = {
            'extraction_successful': True,
            'technical': {
                'duration': 60.0,
                'format_name': 'mp4',
                'video': {
                    'width': 1920,
                    'height': 1080,
                    'codec_name': 'h264'
                }
            },
            'embedded': {
                'title': 'Test Video',
                'description': 'A test video',
                'artist': 'Test Creator',
                'has_embedded_metadata': True
            }
        }
        
        context = summarizer._prepare_context(visual_data, audio_data, metadata)
        
        assert "=== VIDEO METADATA ===" in context
        assert "Duration: 60.0 seconds" in context
        assert "Format: mp4" in context
        assert "Resolution: 1920x1080" in context
        assert "Title: Test Video" in context
        assert "=== AUDIO TRANSCRIPTION ===" in context
        assert "Language: en" in context
        assert "Welcome to the presentation" in context
        assert "=== VISUAL ANALYSIS ===" in context
        assert "[00:00] Person speaking" in context
        assert "[00:30] Slide presentation [SCENE CHANGE]" in context
        
    @patch('src.content_summarizer.OpenAI')
    def test_prepare_context_minimal_data(self, mock_openai_class):
        """Test context preparation with minimal data."""
        mock_openai_class.return_value = MagicMock()
        summarizer = ContentSummarizer("test_key")
        
        visual_data = []
        audio_data = {'has_speech': False}
        metadata = {'extraction_successful': False}
        
        context = summarizer._prepare_context(visual_data, audio_data, metadata)
        
        # Should handle empty/minimal data gracefully
        assert isinstance(context, str)
        # Should not contain section headers for missing data
        assert "=== VIDEO METADATA ===" not in context
        assert "=== AUDIO TRANSCRIPTION ===" not in context
        
    @patch('src.content_summarizer.OpenAI')
    def test_prepare_timeline_data(self, mock_openai_class):
        """Test timeline data preparation."""
        mock_openai_class.return_value = MagicMock()
        summarizer = ContentSummarizer("test_key")
        
        visual_data = [
            {
                'timestamp': 10.0,
                'description': 'Second visual event',
                'scene_change': False
            },
            {
                'timestamp': 0.0,
                'description': 'First visual event',
                'scene_change': True
            }
        ]
        
        audio_data = {
            'transcription': {
                'segments': [
                    {
                        'start': 5.0,
                        'end': 15.0,
                        'text': 'Audio segment in the middle'
                    }
                ]
            }
        }
        
        timeline_data = summarizer._prepare_timeline_data(visual_data, audio_data)
        
        # Should be sorted by timestamp
        lines = timeline_data.split('\n')
        timeline_lines = [line for line in lines if line.startswith('[')]
        
        assert len(timeline_lines) == 3  # 2 visual + 1 audio
        assert "[00:00] VISUAL: First visual event [SCENE CHANGE]" in timeline_lines[0]
        assert "[00:05] AUDIO: Audio segment in the middle" in timeline_lines[1]
        assert "[00:10] VISUAL: Second visual event" in timeline_lines[2]
        
    @patch.object(ContentSummarizer, '_make_api_call')
    @patch('src.content_summarizer.OpenAI')
    def test_summarize_api_failure(self, mock_openai_class, mock_api_call):
        """Test summarization when API call fails."""
        mock_openai_class.return_value = MagicMock()
        mock_api_call.side_effect = ContentSummarizationError("API call failed")
        
        summarizer = ContentSummarizer("test_key")
        
        with pytest.raises(ContentSummarizationError, match="Failed to generate summary"):
            summarizer.summarize([], {}, {})
"""
ContentSummarizer component for generating comprehensive summaries from video analysis.

This module provides the ContentSummarizer class that combines visual and audio
analysis results using OpenAI's GPT-4 to create coherent narratives and summaries.
"""

import logging
import time
from typing import Dict, Any, List, Optional
from openai import OpenAI

logger = logging.getLogger(__name__)


class ContentSummarizationError(Exception):
    """Exception raised when content summarization fails."""
    pass


class ContentSummarizer:
    """
    ContentSummarizer combines analysis results into coherent summaries.
    
    This class uses OpenAI's GPT-4 API to generate comprehensive summaries
    by combining visual analysis, audio transcription, and metadata into
    coherent narratives with timelines and key points.
    """
    
    def __init__(self, api_key: str, model: str = "gpt-4", max_retries: int = 3):
        """
        Initialize ContentSummarizer with OpenAI API key.
        
        Args:
            api_key (str): OpenAI API key
            model (str): OpenAI model to use (default: "gpt-4")
            max_retries (int): Maximum number of retry attempts for API calls
        """
        self.api_key = api_key
        self.model = model
        self.max_retries = max_retries
        self.client = None
        self._initialize_client()
        
    def _initialize_client(self):
        """Initialize OpenAI client."""
        try:
            self.client = OpenAI(api_key=self.api_key)
            logger.info("OpenAI client initialized successfully")
        except Exception as e:
            error_msg = f"Failed to initialize OpenAI client: {e}"
            logger.error(error_msg)
            raise ContentSummarizationError(error_msg)
            
    def _make_api_call(self, messages: List[Dict[str, str]], max_tokens: int = 2000, 
                      temperature: float = 0.7) -> str:
        """
        Make API call to OpenAI with retry logic and exponential backoff.
        
        Args:
            messages (List[Dict[str, str]]): Messages for the API call
            max_tokens (int): Maximum tokens in response
            temperature (float): Temperature for response generation
            
        Returns:
            str: Generated response text
            
        Raises:
            ContentSummarizationError: If API call fails after all retries
        """
        for attempt in range(self.max_retries):
            try:
                logger.debug(f"Making OpenAI API call (attempt {attempt + 1}/{self.max_retries})")
                
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature
                )
                
                result = response.choices[0].message.content.strip()
                logger.debug("OpenAI API call successful")
                return result
                
            except Exception as e:
                logger.warning(f"OpenAI API call attempt {attempt + 1} failed: {e}")
                
                if attempt < self.max_retries - 1:
                    # Exponential backoff: wait 2^attempt seconds
                    wait_time = 2 ** attempt
                    logger.info(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    error_msg = f"OpenAI API call failed after {self.max_retries} attempts: {e}"
                    logger.error(error_msg)
                    raise ContentSummarizationError(error_msg)
                    
    def summarize(self, visual_data: List[Dict[str, Any]], 
                 audio_data: Dict[str, Any], 
                 metadata: Dict[str, Any]) -> str:
        """
        Generate comprehensive summary from all analysis results.
        
        Args:
            visual_data (List[Dict[str, Any]]): Visual analysis results with timestamps
            audio_data (Dict[str, Any]): Audio analysis and transcription results
            metadata (Dict[str, Any]): Video metadata and embedded information
            
        Returns:
            str: Comprehensive summary combining all analysis results
            
        Raises:
            ContentSummarizationError: If summarization fails
        """
        try:
            logger.info("Generating comprehensive summary from analysis results")
            
            # Prepare context for GPT-4
            context = self._prepare_context(visual_data, audio_data, metadata)
            
            # Create prompt for comprehensive summary
            system_prompt = """You are an expert video content analyzer. Your task is to create a comprehensive, coherent summary of a video based on visual analysis, audio transcription, and metadata.

Create a well-structured summary that includes:
1. Overview of the video content and purpose
2. Main topics and themes discussed
3. Key visual elements and scenes
4. Important information from the audio/speech
5. Overall narrative flow and structure

Write in a clear, engaging style that captures the essence of the video content. Focus on the most important and interesting aspects."""

            user_prompt = f"""Please analyze this video content and create a comprehensive summary:

{context}

Provide a detailed, coherent summary that combines all the available information into a narrative that explains what this video is about, what happens in it, and what the main messages or content are."""

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
            
            summary = self._make_api_call(messages, max_tokens=2000, temperature=0.7)
            
            logger.info("Comprehensive summary generated successfully")
            return summary
            
        except Exception as e:
            error_msg = f"Failed to generate summary: {e}"
            logger.error(error_msg)
            raise ContentSummarizationError(error_msg)
            
    def generate_timeline(self, visual_data: List[Dict[str, Any]], 
                         audio_data: Dict[str, Any]) -> str:
        """
        Create chronological timeline of events from visual and audio data.
        
        Args:
            visual_data (List[Dict[str, Any]]): Visual analysis results with timestamps
            audio_data (Dict[str, Any]): Audio analysis and transcription results
            
        Returns:
            str: Chronological timeline of video events
            
        Raises:
            ContentSummarizationError: If timeline generation fails
        """
        try:
            logger.info("Generating chronological timeline")
            
            # Prepare timeline data
            timeline_data = self._prepare_timeline_data(visual_data, audio_data)
            
            system_prompt = """You are creating a chronological timeline of video events. Based on the visual descriptions and audio transcription with timestamps, create a clear timeline that shows what happens when in the video.

Format the timeline as:
[MM:SS] - Description of what's happening (visual and/or audio)

Focus on significant events, scene changes, and important spoken content. Combine visual and audio information for each time period to give a complete picture of what's occurring."""

            user_prompt = f"""Create a chronological timeline from this video analysis data:

{timeline_data}

Generate a clear, chronological timeline that combines visual and audio events."""

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
            
            timeline = self._make_api_call(messages, max_tokens=1500, temperature=0.5)
            
            logger.info("Timeline generated successfully")
            return timeline
            
        except Exception as e:
            error_msg = f"Failed to generate timeline: {e}"
            logger.error(error_msg)
            raise ContentSummarizationError(error_msg)
            
    def extract_key_points(self, summary: str) -> List[str]:
        """
        Extract main points and topics from a summary.
        
        Args:
            summary (str): Summary text to extract key points from
            
        Returns:
            List[str]: List of key points and main topics
            
        Raises:
            ContentSummarizationError: If key point extraction fails
        """
        try:
            logger.info("Extracting key points from summary")
            
            system_prompt = """You are extracting key points from a video summary. Identify the main topics, important information, and key takeaways.

Return a list of key points, each on a separate line, starting with "- ". Focus on:
- Main topics discussed
- Important facts or information presented
- Key conclusions or messages
- Significant events or moments

Keep each point concise but informative (1-2 sentences maximum)."""

            user_prompt = f"""Extract the key points from this video summary:

{summary}

Provide a list of the main points and topics covered."""

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
            
            key_points_text = self._make_api_call(messages, max_tokens=800, temperature=0.3)
            
            # Parse key points into list
            key_points = []
            for line in key_points_text.split('\n'):
                line = line.strip()
                if line.startswith('- '):
                    key_points.append(line[2:].strip())
                elif line and not line.startswith('-') and len(key_points) == 0:
                    # Handle case where response doesn't use bullet points
                    key_points.append(line)
                    
            logger.info(f"Extracted {len(key_points)} key points")
            return key_points
            
        except Exception as e:
            error_msg = f"Failed to extract key points: {e}"
            logger.error(error_msg)
            raise ContentSummarizationError(error_msg)
            
    def _prepare_context(self, visual_data: List[Dict[str, Any]], 
                        audio_data: Dict[str, Any], 
                        metadata: Dict[str, Any]) -> str:
        """Prepare context string for GPT-4 from analysis results."""
        context_parts = []
        
        # Add metadata information
        if metadata.get('extraction_successful', False):
            context_parts.append("=== VIDEO METADATA ===")
            
            technical = metadata.get('technical', {})
            if technical:
                context_parts.append(f"Duration: {technical.get('duration', 'Unknown')} seconds")
                context_parts.append(f"Format: {technical.get('format_name', 'Unknown')}")
                
                video_info = technical.get('video', {})
                if video_info:
                    context_parts.append(f"Resolution: {video_info.get('width', 0)}x{video_info.get('height', 0)}")
                    context_parts.append(f"Video Codec: {video_info.get('codec_name', 'Unknown')}")
                    
            embedded = metadata.get('embedded', {})
            if embedded and embedded.get('has_embedded_metadata', False):
                if embedded.get('title'):
                    context_parts.append(f"Title: {embedded['title']}")
                if embedded.get('description'):
                    context_parts.append(f"Description: {embedded['description']}")
                if embedded.get('artist'):
                    context_parts.append(f"Creator: {embedded['artist']}")
                    
        # Add audio transcription
        if audio_data.get('has_speech', False):
            context_parts.append("\n=== AUDIO TRANSCRIPTION ===")
            transcription = audio_data.get('transcription', {})
            context_parts.append(f"Language: {transcription.get('language', 'Unknown')}")
            context_parts.append(f"Transcribed Text: {transcription.get('text', '')}")
            
            # Add segments with timestamps if available
            segments = transcription.get('segments', [])
            if segments:
                context_parts.append("\nTranscription Segments:")
                for segment in segments[:10]:  # Limit to first 10 segments
                    start_time = self._format_timestamp(segment.get('start', 0))
                    end_time = self._format_timestamp(segment.get('end', 0))
                    text = segment.get('text', '').strip()
                    if text:
                        context_parts.append(f"[{start_time}-{end_time}] {text}")
                        
        # Add visual analysis
        if visual_data:
            context_parts.append("\n=== VISUAL ANALYSIS ===")
            context_parts.append("Frame-by-frame descriptions:")
            
            for i, frame_data in enumerate(visual_data[:15]):  # Limit to first 15 frames
                timestamp = self._format_timestamp(frame_data.get('timestamp', 0))
                description = frame_data.get('description', '')
                scene_change = frame_data.get('scene_change', False)
                
                scene_marker = " [SCENE CHANGE]" if scene_change else ""
                context_parts.append(f"[{timestamp}] {description}{scene_marker}")
                
        return '\n'.join(context_parts)
        
    def _prepare_timeline_data(self, visual_data: List[Dict[str, Any]], 
                              audio_data: Dict[str, Any]) -> str:
        """Prepare timeline data combining visual and audio information."""
        timeline_parts = []
        
        # Combine visual and audio data by timestamp
        all_events = []
        
        # Add visual events
        for frame_data in visual_data:
            timestamp = frame_data.get('timestamp', 0)
            description = frame_data.get('description', '')
            scene_change = frame_data.get('scene_change', False)
            
            event = {
                'timestamp': timestamp,
                'type': 'visual',
                'description': description,
                'scene_change': scene_change
            }
            all_events.append(event)
            
        # Add audio segments
        transcription = audio_data.get('transcription', {})
        segments = transcription.get('segments', [])
        
        for segment in segments:
            start_time = segment.get('start', 0)
            text = segment.get('text', '').strip()
            
            if text:
                event = {
                    'timestamp': start_time,
                    'type': 'audio',
                    'description': text
                }
                all_events.append(event)
                
        # Sort events by timestamp
        all_events.sort(key=lambda x: x['timestamp'])
        
        # Format timeline
        timeline_parts.append("Timeline Data (Visual and Audio Events):")
        
        for event in all_events:
            timestamp_str = self._format_timestamp(event['timestamp'])
            event_type = str(event['type']).upper()  # Convert to string first
            description = event['description']
            
            if event.get('scene_change'):
                timeline_parts.append(f"[{timestamp_str}] {event_type}: {description} [SCENE CHANGE]")
            else:
                timeline_parts.append(f"[{timestamp_str}] {event_type}: {description}")
                
        return '\n'.join(timeline_parts)
        
    def _format_timestamp(self, seconds: float) -> str:
        """Format timestamp in MM:SS format."""
        minutes = int(seconds // 60)
        seconds = int(seconds % 60)
        return f"{minutes:02d}:{seconds:02d}"
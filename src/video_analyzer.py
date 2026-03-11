"""
Main VideoAnalyzer orchestrator for the Video Content Analyzer system.

This module provides the VideoAnalyzer class that coordinates all analysis components
to perform comprehensive video content analysis including visual, audio, and metadata extraction.
"""

import os
import logging
from typing import Dict, Any, Optional
from datetime import datetime
from tqdm import tqdm
import yaml

from .video_loader import VideoLoader, VideoLoadError
from .visual_analyzer import VisualAnalyzer, VisualAnalysisError
from .audio_analyzer import AudioAnalyzer, AudioAnalysisError
from .metadata_extractor import MetadataExtractor, MetadataExtractionError
from .content_summarizer import ContentSummarizer, ContentSummarizationError
from .data_models import VideoInfo, FrameAnalysis, AudioTranscription, AnalysisReport

logger = logging.getLogger(__name__)


class VideoAnalysisError(Exception):
    """Exception raised when video analysis fails."""
    pass


class VideoAnalyzer:
    """
    Main VideoAnalyzer orchestrator that coordinates all analysis components.
    
    This class manages the complete video analysis pipeline including:
    - Video loading and validation
    - Visual content analysis
    - Audio transcription and language detection
    - Metadata extraction
    - Content summarization and report generation
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize VideoAnalyzer with configuration.
        
        Args:
            config (Dict[str, Any], optional): Configuration dictionary. If None, loads default config.
        """
        self.config = config or self._load_default_config()
        self.components = {}
        self._initialize_components()
        
    def _load_default_config(self) -> Dict[str, Any]:
        """Load default configuration."""
        default_config = {
            'video': {
                'supported_formats': ['.mp4', '.avi', '.mov', '.mkv', '.webm'],
                'frame_sampling_rate': 2.0
            },
            'visual': {
                'model': 'Salesforce/blip2-opt-2.7b',
                'device': 'cpu',
                'batch_size': 4
            },
            'audio': {
                'whisper_model': 'base',
                'device': 'cpu',
                'language': None
            },
            'summarization': {
                'model': 'gpt-4',
                'max_tokens': 2000,
                'temperature': 0.7
            },
            'output': {
                'format': 'txt',
                'encoding': 'utf-8',
                'overwrite': False
            },
            'logging': {
                'level': 'INFO'
            }
        }
        
        # Try to load from config file if it exists
        config_path = 'config/config.yaml'
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    file_config = yaml.safe_load(f)
                    if file_config:
                        # Merge file config with defaults
                        self._deep_merge(default_config, file_config)
                        logger.info(f"Loaded configuration from {config_path}")
            except Exception as e:
                logger.warning(f"Failed to load config from {config_path}: {e}")
                
        return default_config
        
    def _deep_merge(self, base: Dict[str, Any], update: Dict[str, Any]) -> None:
        """Deep merge update dict into base dict."""
        for key, value in update.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._deep_merge(base[key], value)
            else:
                base[key] = value
                
    def _initialize_components(self):
        """Initialize all analysis components."""
        try:
            logger.info("Initializing VideoAnalyzer components")
            
            # Initialize visual analyzer
            visual_config = self.config.get('visual', {})
            self.components['visual'] = VisualAnalyzer(
                model_name=visual_config.get('model', 'Salesforce/blip2-opt-2.7b'),
                device=visual_config.get('device', 'cpu')
            )
            
            # Initialize audio analyzer
            audio_config = self.config.get('audio', {})
            self.components['audio'] = AudioAnalyzer(
                model_size=audio_config.get('whisper_model', 'base'),
                device=audio_config.get('device', 'cpu')
            )
            
            # Initialize content summarizer (if API key available)
            openai_api_key = os.getenv('OPENAI_API_KEY')
            if openai_api_key:
                summarization_config = self.config.get('summarization', {})
                self.components['summarizer'] = ContentSummarizer(
                    api_key=openai_api_key,
                    model=summarization_config.get('model', 'gpt-4')
                )
                logger.info("ContentSummarizer initialized with OpenAI API")
            else:
                logger.warning("OPENAI_API_KEY not found. Summarization will be skipped.")
                self.components['summarizer'] = None
                
            logger.info("All components initialized successfully")
            
        except Exception as e:
            error_msg = f"Failed to initialize components: {e}"
            logger.error(error_msg)
            raise VideoAnalysisError(error_msg)
            
    def analyze(self, video_path: str, output_path: Optional[str] = None, 
               detailed: bool = False) -> str:
        """
        Perform complete video analysis.
        
        Args:
            video_path (str): Path to video file
            output_path (str, optional): Path for output report. If None, auto-generated.
            detailed (bool): Whether to perform detailed analysis (more frames, deeper descriptions)
            
        Returns:
            str: Path to generated analysis report
            
        Raises:
            VideoAnalysisError: If analysis fails
        """
        try:
            logger.info(f"Starting video analysis: {video_path}")
            
            # Initialize progress tracking
            total_steps = 6  # Load, Visual, Audio, Metadata, Summarize, Save
            
            # Main progress bar
            with tqdm(total=total_steps, desc="🎬 Video Analysis", unit="step", 
                     bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]") as main_pbar:
                
                # Step 1: Load and validate video
                main_pbar.set_description("📁 Loading video")
                video_loader = VideoLoader(video_path)
                video_loader.validate()
                video_info_dict = video_loader.get_video_info()
                video_capture = video_loader.load()
                
                # Create VideoInfo object
                video_info = VideoInfo(
                    path=video_info_dict['path'],
                    duration=video_info_dict['duration'],
                    fps=video_info_dict['fps'],
                    width=video_info_dict['width'],
                    height=video_info_dict['height'],
                    codec=video_info_dict['codec'],
                    bitrate=video_info_dict['bitrate'],
                    file_size=video_info_dict['file_size']
                )
                main_pbar.update(1)
                
                # Step 2: Visual analysis
                main_pbar.set_description("👁️ Analyzing visual content")
                visual_analysis = []
                try:
                    sampling_rate = self._get_sampling_rate(detailed)
                    visual_results = self.components['visual'].analyze_video(video_capture, sampling_rate)
                    
                    for result in visual_results:
                        frame_analysis = FrameAnalysis(
                            timestamp=result['timestamp'],
                            frame_number=result['frame_number'],
                            description=result['description'],
                            scene_change=result.get('scene_change', False)
                        )
                        visual_analysis.append(frame_analysis)
                        
                    logger.info(f"Visual analysis completed: {len(visual_analysis)} frames analyzed")
                    
                except Exception as e:
                    logger.error(f"Visual analysis failed: {e}")
                    # Continue with empty visual analysis
                    
                finally:
                    video_capture.release()
                    
                main_pbar.update(1)
                
                # Step 3: Audio analysis
                main_pbar.set_description("🎤 Transcribing audio")
                audio_transcription = None
                try:
                    audio_results = self.components['audio'].analyze_audio(video_path)
                    
                    if audio_results.get('has_speech', False):
                        transcription_data = audio_results['transcription']
                        
                        # Convert segments to TranscriptionSegment objects
                        from .data_models import TranscriptionSegment
                        segments = []
                        for seg in transcription_data.get('segments', []):
                            segment = TranscriptionSegment(
                                start=seg['start'],
                                end=seg['end'],
                                text=seg['text'],
                                language=seg['language']
                            )
                            segments.append(segment)
                            
                        audio_transcription = AudioTranscription(
                            text=transcription_data['text'],
                            language=transcription_data['language'],
                            segments=segments
                        )
                        
                    logger.info(f"Audio analysis completed: {audio_results.get('detected_language', 'unknown')} detected")
                    
                except Exception as e:
                    logger.error(f"Audio analysis failed: {e}")
                    # Continue without audio transcription
                    
                main_pbar.update(1)
                
                # Step 4: Metadata extraction
                main_pbar.set_description("📊 Extracting metadata")
                metadata = {}
                try:
                    metadata_extractor = MetadataExtractor(video_path)
                    metadata = metadata_extractor.extract_metadata()
                    logger.info("Metadata extraction completed")
                    
                except Exception as e:
                    logger.error(f"Metadata extraction failed: {e}")
                    # Continue with empty metadata
                    
                main_pbar.update(1)
                
                # Step 5: Content summarization
                main_pbar.set_description("📝 Generating summary")
                summary = ""
                key_points = []
                timeline = ""
                
                if self.components['summarizer'] and (visual_analysis or audio_transcription):
                    try:
                        # Prepare data for summarization
                        visual_data = [
                            {
                                'timestamp': frame.timestamp,
                                'description': frame.description,
                                'scene_change': frame.scene_change
                            }
                            for frame in visual_analysis
                        ]
                        
                        audio_data = {}
                        if audio_transcription:
                            audio_data = {
                                'has_speech': True,
                                'transcription': {
                                    'text': audio_transcription.text,
                                    'language': audio_transcription.language,
                                    'segments': [
                                        {
                                            'start': seg.start,
                                            'end': seg.end,
                                            'text': seg.text
                                        }
                                        for seg in audio_transcription.segments
                                    ]
                                }
                            }
                        else:
                            audio_data = {'has_speech': False}
                            
                        # Generate summary
                        summary = self.components['summarizer'].summarize(visual_data, audio_data, metadata)
                        
                        # Generate timeline
                        if visual_analysis or audio_transcription:
                            timeline = self.components['summarizer'].generate_timeline(visual_data, audio_data)
                            
                        # Extract key points
                        if summary:
                            key_points = self.components['summarizer'].extract_key_points(summary)
                            
                        logger.info("Content summarization completed")
                        
                    except Exception as e:
                        logger.error(f"Content summarization failed: {e}")
                        # Continue without summary
                        
                main_pbar.update(1)
                
                # Step 6: Create and save report
                main_pbar.set_description("💾 Saving report")
                
                # Create analysis report
                report = AnalysisReport(
                    video_info=video_info,
                    metadata=metadata,
                    visual_analysis=visual_analysis,
                    audio_transcription=audio_transcription,
                    summary=summary,
                    key_points=key_points,
                    timeline=timeline,
                    generated_at=datetime.now()
                )
                
                # Generate output path if not provided
                if output_path is None:
                    base_name = os.path.splitext(os.path.basename(video_path))[0]
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    output_path = f"{base_name}_analysis_{timestamp}.txt"
                    
                # Save report
                final_path = self.save_report(report, output_path)
                main_pbar.update(1)
                
                main_pbar.set_description("✅ Analysis complete")
                
            logger.info(f"Video analysis completed successfully. Report saved to: {final_path}")
            return final_path
            
        except Exception as e:
            error_msg = f"Video analysis failed: {e}"
            logger.error(error_msg)
            raise VideoAnalysisError(error_msg)
            
    def _get_sampling_rate(self, detailed: bool) -> float:
        """Get frame sampling rate based on analysis mode."""
        base_rate = self.config.get('video', {}).get('frame_sampling_rate', 2.0)
        
        if detailed:
            # Detailed mode: sample more frequently (half the interval)
            return base_rate / 2.0
        else:
            # Quick mode: use base rate
            return base_rate
            
    def save_report(self, report: AnalysisReport, output_path: str) -> None:
        """
        Save analysis report to text file.
        
        Args:
            report (AnalysisReport): Analysis report to save
            output_path (str): Path for output file
            
        Raises:
            VideoAnalysisError: If saving fails
        """
        try:
            # Handle file conflicts
            final_output_path = self._handle_file_conflicts(output_path)
            
            # Generate text report
            text_report = report.to_text_report()
            
            # Write to file with UTF-8 encoding
            output_config = self.config.get('output', {})
            encoding = output_config.get('encoding', 'utf-8')
            
            with open(final_output_path, 'w', encoding=encoding) as f:
                f.write(text_report)
                
            logger.info(f"Report saved successfully to: {final_output_path}")
            
        except Exception as e:
            error_msg = f"Failed to save report to {output_path}: {e}"
            logger.error(error_msg)
            raise VideoAnalysisError(error_msg)
            
    def _handle_file_conflicts(self, output_path: str) -> str:
        """Handle file conflicts based on configuration."""
        output_config = self.config.get('output', {})
        overwrite = output_config.get('overwrite', False)
        
        if not os.path.exists(output_path) or overwrite:
            return output_path
            
        # Create unique filename
        base, ext = os.path.splitext(output_path)
        counter = 1
        
        while os.path.exists(f"{base}_{counter}{ext}"):
            counter += 1
            
        unique_path = f"{base}_{counter}{ext}"
        logger.info(f"File exists, creating unique name: {unique_path}")
        return unique_path
        
    def get_analysis_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the analyzer configuration and capabilities.
        
        Returns:
            Dict[str, Any]: Statistics and configuration information
        """
        stats = {
            'config': self.config,
            'components_initialized': list(self.components.keys()),
            'visual_model': self.config.get('visual', {}).get('model', 'Unknown'),
            'audio_model': self.config.get('audio', {}).get('whisper_model', 'Unknown'),
            'summarization_available': self.components.get('summarizer') is not None,
            'supported_formats': self.config.get('video', {}).get('supported_formats', [])
        }
        
        return stats
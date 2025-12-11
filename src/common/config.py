"""Configuration management for ML pipelines."""

import os
from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field, validator


class GPUConfig(BaseModel):
    """GPU configuration settings."""
    enabled: bool = True
    memory_limit_mb: Optional[int] = 9216


class ModelConfig(BaseModel):
    """Model configuration settings."""
    base_dir: str = "models"
    tokenizer: str = "nlpaueb/bert-base-greek-uncased-v1"
    rough_model_path: Optional[str] = None
    fine_model_path: Optional[str] = None

    @validator('base_dir')
    def validate_base_dir(cls, v):
        """Ensure base_dir is a valid path."""
        return str(Path(v))


class ThresholdsConfig(BaseModel):
    """Threshold configuration for classification."""
    algo_threshold: float = Field(0.8, ge=0.0, le=1.0)
    algo_sub_threshold: float = Field(0.5, ge=0.0, le=1.0)
    rough_threshold: float = Field(0.8, ge=0.0, le=1.0)
    fine_threshold: float = Field(0.55, ge=0.0, le=1.0)


class ProcessingConfig(BaseModel):
    """Processing configuration."""
    batch_size: int = Field(16, gt=0)
    max_length: int = Field(512, gt=0)


class LoggingConfig(BaseModel):
    """Logging configuration."""
    level: str = "INFO"
    file: str = "logs/pipeline.log"
    console: bool = True

    @validator('level')
    def validate_log_level(cls, v):
        """Validate log level."""
        valid_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
        v = v.upper()
        if v not in valid_levels:
            raise ValueError(f"Log level must be one of: {valid_levels}")
        return v


class PipelineConfig(BaseModel):
    """Main pipeline configuration."""
    pipeline_name: str = "default"
    models: ModelConfig = Field(default_factory=ModelConfig)
    gpu: GPUConfig = Field(default_factory=GPUConfig)
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    # API Keys from environment variables
    azure_openai_key: Optional[str] = None
    azure_openai_endpoint: Optional[str] = None
    openai_api_key: Optional[str] = None

    def __init__(self, **data):
        super().__init__(**data)
        # Load API keys from environment if not provided
        if not self.azure_openai_key:
            self.azure_openai_key = os.getenv('AZURE_OPENAI_API_KEY')
        if not self.azure_openai_endpoint:
            self.azure_openai_endpoint = os.getenv('AZURE_OPENAI_ENDPOINT')
        if not self.openai_api_key:
            self.openai_api_key = os.getenv('OPENAI_API_KEY')

    class Config:
        env_file = '.env'
        env_file_encoding = 'utf-8'


def load_config(config_path: str) -> PipelineConfig:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to YAML configuration file

    Returns:
        PipelineConfig instance

    Example:
        >>> config = load_config('config/pipeline_325.yaml')
        >>> print(config.processing.batch_size)
        16
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)

    return PipelineConfig(**config_dict)


def save_config(config: PipelineConfig, config_path: str) -> None:
    """
    Save configuration to YAML file.

    Args:
        config: PipelineConfig instance
        config_path: Path to save YAML file

    Example:
        >>> config = PipelineConfig(pipeline_name="my_pipeline")
        >>> save_config(config, 'config/my_config.yaml')
    """
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert to dict, excluding None values and API keys
    config_dict = config.dict(exclude_none=True, exclude={
        'azure_openai_key', 'azure_openai_endpoint', 'openai_api_key'
    })

    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)

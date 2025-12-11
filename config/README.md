# Configuration Guide

This directory contains YAML configuration files for different pipelines.

## Configuration Files

- **`pipeline_325.yaml`**: Two-stage classification pipeline configuration
- **`config.template.yaml`**: Template for creating custom configurations

## Configuration Structure

All configuration files follow this structure:

```yaml
pipeline_name: "your_pipeline_name"

models:
  base_dir: "data/models"              # Base directory for models
  tokenizer: "nlpaueb/bert-base-greek-uncased-v1"
  rough_model_path: "path/to/rough"    # Relative to base_dir
  fine_model_path: "path/to/fine"      # Relative to base_dir

thresholds:
  algo_threshold: 0.8                  # Main correction threshold
  algo_sub_threshold: 0.5              # Sub-threshold for neighbors
  rough_threshold: 0.8                 # Rough classification threshold
  fine_threshold: 0.55                 # Fine classification threshold

gpu:
  enabled: true                        # Enable GPU acceleration
  memory_limit_mb: 9216                # GPU memory limit (9GB)

processing:
  batch_size: 16                       # Batch size for inference
  max_length: 512                      # Maximum sequence length

logging:
  level: "INFO"                        # Log level (DEBUG, INFO, WARNING, ERROR)
  file: "logs/pipeline.log"            # Log file path
  console: true                        # Also log to console
```

## Using Configuration Files

### In Python Code

```python
from src.common.config import load_config

# Load configuration
config = load_config('config/pipeline_325.yaml')

# Access configuration values
print(config.processing.batch_size)  # 16
print(config.gpu.memory_limit_mb)    # 9216
```

### Command Line

```bash
python examples/run_classification_demo.py --config config/pipeline_325.yaml
```

## Creating Custom Configurations

1. Copy the template:
```bash
cp config/config.template.yaml config/my_pipeline.yaml
```

2. Edit values:
```yaml
pipeline_name: "my_custom_pipeline"

models:
  rough_model_path: "my_models/rough"
  fine_model_path: "my_models/fine"

thresholds:
  rough_threshold: 0.75  # Adjust for your data
  fine_threshold: 0.60

processing:
  batch_size: 32  # Larger batch if you have more GPU memory
```

3. Use your configuration:
```python
config = load_config('config/my_pipeline.yaml')
```

## Environment Variable Overrides

Some settings can be overridden with environment variables (set in `.env`):

```bash
# .env file
GPU_MEMORY_LIMIT=9216
LOG_LEVEL=DEBUG
AZURE_OPENAI_API_KEY=your-key
```

These override corresponding config file values.

## API Keys

**Important**: API keys should NEVER be in config files. Use environment variables:

```python
# API keys are loaded from environment
config = load_config('config/pipeline.yaml')
print(config.azure_openai_key)  # Loaded from AZURE_OPENAI_API_KEY env var
```

Set in `.env` file:
```bash
AZURE_OPENAI_API_KEY=your-key-here
AZURE_OPENAI_ENDPOINT=https://your-endpoint.openai.azure.com/
```

## Validation

The configuration system uses Pydantic for validation:

- **Type checking**: Ensures values are correct types
- **Range validation**: e.g., thresholds must be 0.0-1.0
- **Required fields**: Errors if required fields missing

Example error:
```
ValidationError: thresholds.algo_threshold
  ensure this value is less than or equal to 1.0
```

## Configuration Profiles

Create different configs for different scenarios:

- **`config/dev.yaml`**: Development (small batch, verbose logging)
- **`config/prod.yaml`**: Production (larger batch, optimized settings)
- **`config/test.yaml`**: Testing (mock models, small data)

## Best Practices

1. **Version Control**: Commit config files, NOT .env files
2. **Documentation**: Comment unusual threshold values
3. **Defaults**: Use sensible defaults, override only when needed
4. **Validation**: Run with small data first to test configuration
5. **Naming**: Use descriptive pipeline names

## Troubleshooting

### Model Not Found
```
Error: Model path does not exist: data/models/classification/rough_model
```
→ Check `models.base_dir` and model paths are correct

### Invalid Threshold
```
ValidationError: thresholds.rough_threshold
  ensure this value is less than or equal to 1.0
```
→ Thresholds must be between 0.0 and 1.0

### GPU Out of Memory
```
Error: OOM when allocating tensor
```
→ Reduce `gpu.memory_limit_mb` or `processing.batch_size`

## Example Configurations

### High Precision (Lower Recall)
```yaml
thresholds:
  rough_threshold: 0.9   # Stricter rough filtering
  fine_threshold: 0.7     # Higher confidence requirement
```

### High Recall (Lower Precision)
```yaml
thresholds:
  rough_threshold: 0.7   # More lenient rough filtering
  fine_threshold: 0.4     # Accept lower confidence
```

### CPU-Only
```yaml
gpu:
  enabled: false         # Disable GPU

processing:
  batch_size: 4          # Smaller batch for CPU
```

### Large GPU
```yaml
gpu:
  memory_limit_mb: 20480  # 20GB

processing:
  batch_size: 64          # Larger batch
```

import argparse
import sys
import os
import yaml
import json
import time
import logging
import numpy as np
import pandas as pd

def parse_args():
    """Configures and parses command-line arguments."""
    parser = argparse.ArgumentParser(description="MLOps Batch Signal Pipeline")
    parser.add_argument('--input', required=True, help="Path to input data.csv")
    parser.add_argument('--config', required=True, help="Path to config.yaml")
    parser.add_argument('--output', required=True, help="Path where metrics.json will be saved")
    parser.add_argument('--log-file', required=True, help="Path where run.log will be saved")
    return parser.parse_args()

def setup_logging(log_file_path):
    """Sets up Python logging to output to both a file and the console."""
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.INFO)
    
    # Clear any existing handlers to prevent duplicate logging
    if logger.hasHandlers():
        logger.handlers.clear()
        
    formatter = logging.Formatter('[%(asctime)s] %(levelname)s: %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    
    # File Handler
    file_handler = logging.FileHandler(log_file_path, mode='w')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # Stream Handler (Console)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    
    return logger

def write_metrics(output_path, metrics):
    """Writes the metrics directory as a structured JSON file to disk."""
    try:
        with open(output_path, 'w') as f:
            json.dump(metrics, f, indent=4)
        # Required by Docker spec: must print final metrics JSON to stdout
        print(json.dumps(metrics, indent=4))
    except Exception as e:
        print(f"Error writing metrics JSON: {e}")

def load_config(config_path):
    """Loads and validates the YAML configuration file."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
        
    if not isinstance(config, dict):
        raise ValueError("Invalid config structure: Expected a dictionary.")
        
    required_fields = ['seed', 'window', 'version']
    for field in required_fields:
        if field not in config:
            raise ValueError(f"Missing required config field: '{field}'")
            
    return config

def load_and_validate_dataset(data_path):
    """Loads and validates the CSV dataset according to requirements."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Input file not found at path: {data_path}")
    if os.path.getsize(data_path) == 0:
        raise ValueError("The input CSV file is completely empty.")
        
    with open(data_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
        
    if not lines:
        raise ValueError("The input CSV file contains no data rows.")
        
    headers = [h.strip().lower().replace('"', '').replace("'", "") for h in lines[0].split(',')]
    
    data_rows = []
    for line in lines[1:]:
        row = [r.strip() for r in line.split(',')]
        if len(row) == len(headers):
            data_rows.append(row)
            
    df = pd.DataFrame(data_rows, columns=headers)
    
    numeric_cols = ['open', 'high', 'low', 'close', 'volume_btc', 'volume_usd']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    if 'close' not in df.columns:
        raise ValueError("Missing required column: 'close' column not found.")
        
    return df

def generate_signals(df, window, logger):
    """Computes the rolling mean and binary trading signals."""
    logger.info(f"Computing rolling mean using window size: {window}")
    df['rolling_mean'] = df['close'].rolling(window=window).mean()
    
    logger.info("Generating binary trading signals (close vs rolling mean)")
    df['signal'] = np.where(df['close'] > df['rolling_mean'], 1, 0)
    
    # Consistently exclude first window-1 rows
    df.loc[df['rolling_mean'].isna(), 'signal'] = 0
    return df

def main():
    start_time = time.time()
    args = parse_args()
    
    # Setup logging configuration first thing
    logger = setup_logging(args.log_file)
    logger.info("Job started.")
    
    version = "v1"
    seed = 42
    
    try:
        # 1. Load config
        logger.info(f"Loading configuration file from: {args.config}")
        config = load_config(args.config)
        version = config['version']
        seed = config['seed']
        logger.info(f"Config loaded + validated successfully (seed={seed}, window={config['window']}, version='{version}')")
        
        # 2. Set seed
        np.random.seed(seed)
        logger.info(f"Deterministic random seed set to: {seed}")
        
        # 3. Load dataset
        logger.info(f"Loading dataset from: {args.input}")
        df = load_and_validate_dataset(args.input)
        logger.info(f"Rows loaded: {len(df)}")
        
        # 4. Process signals
        df = generate_signals(df, config['window'], logger)
        
        # 5. Calculate Metrics
        end_time = time.time()
        latency_ms = int((end_time - start_time) * 1000)
        
        success_metrics = {
            "version": version,
            "rows_processed": len(df),
            "metric": "signal_rate",
            "value": float(round(df['signal'].mean(), 4)),
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success"
        }
        
        logger.info(f"Metrics summary computed: {success_metrics}")
        logger.info("Job end. Status: success")
        
        # Print final JSON to stdout and save to disk
        write_metrics(args.output, success_metrics)
        sys.exit(0)
        
    except Exception as e:
        end_time = time.time()
        latency_ms = int((end_time - start_time) * 1000)
        
        error_metrics = {
            "version": version,
            "status": "error",
            "error_message": str(e)
        }
        
        logger.error(f"Validation or processing error encountered: {str(e)}")
        logger.info("Job end. Status: error")
        
        write_metrics(args.output, error_metrics)
        sys.exit(1)

if __name__ == "__main__":
    main()
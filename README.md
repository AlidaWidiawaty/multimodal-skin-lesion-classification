This repository contains code for **Multimodal Skin Lesion Classification**.  

⚠️ Important Notes:
- The code **cannot be run directly** on a standard local machine.  
- A **GPU-enabled environment or server** is required for execution.  
- The dataset used for experiments is **private and not included** in this repository due to privacy concerns.  

---

## Requirements
- Python 3.9 and above
- CUDA-enabled GPU (recommended)
- Virtual environment (optional but recommended)
- Dependencies listed in `requirements.txt`

---

## Installation
1. Clone this repository:
   ```bash
   git clone https://github.com/AlidaWidiawaty/multimodal-skin-lesion-classification.git
   cd multimodal-skin-lesion-classification
````

2. Create a virtual environment & install dependencies:

   ```bash
   python -m venv venv
   source venv/bin/activate   # Linux/Mac
   venv\Scripts\activate      # Windows

   pip install -r requirements.txt
   ```

---

## How to Run

1. Prepare your dataset (see [Dataset Preparation](#dataset-preparation)).

2. Run the shell script to start training or evaluation:

   ```bash
   bash script.sh
   ```

3. Ensure you have access to a cluster with SLURM (e.g., sbatch is available).

---

## Dataset Preparation

The dataset is **not provided** in this repository due to privacy restrictions.
To use this project, you must prepare your own dataset.

Expected structure:

```
dataset/
  class1/
  class2/
    ...
```

Then, update the dataset path in `script.sh` or in your configuration files.

---

## File Structure

```
project-name/
│── scripts/              # Source code
│── script.sh         # Script to run training
│── requirements.txt  # Dependencies
│── README.md         # Documentation
└── ...
```

---

## Example Script (`script.sh`)

```bash
#!/bin/bash

# Activate virtual environment
source venv/bin/activate

# Variables
DATASET_PATH="/path/to/your/dataset"
OUTPUT_DIR="./outputs"
MODEL_NAME="resnet50"
EPOCHS=50
BATCH_SIZE=32

# Run training
python src/train.py \
  --dataset $DATASET_PATH \
  --output $OUTPUT_DIR \
  --model $MODEL_NAME \
  --epochs $EPOCHS \
  --batch_size $BATCH_SIZE
```

Make sure to make the script executable:

```bash
chmod +x script.sh
```

Then run:

```bash
./script.sh
```

---

## Notes

* Running without a GPU will be extremely slow or may not work.
* Results may vary depending on the dataset you provide.
* Adjust hyperparameters in `script.sh` according to your needs.

Got it 👍 I’ll translate and polish the README into English, keeping the details consistent with your **SLURM + GPU cluster setup**.

---

### `README.md`

````markdown
# Project Title

## Overview
This repository contains code for **[your project name]**.  

⚠️ Important Notes:
- The code **cannot be executed directly** on a regular laptop/PC.  
- It requires a **GPU-enabled cluster/server with SLURM scheduler**.  
- The dataset is **not included** in this repository due to privacy restrictions.  

---

## Requirements
- Python 3.x
- SLURM workload manager
- CUDA-enabled GPU environment
- Dependencies listed in `requirements.txt`

---

## Installation
1. Clone this repository:
   ```bash
   git clone https://github.com/username/project-name.git
   cd project-name
````

2. Prepare your dataset (see [Dataset Preparation](#dataset-preparation)).

3. Ensure you have access to a **cluster with SLURM** (e.g., `sbatch` is available).

---

## How to Run

1. Edit `script.sh` according to your needs:

   * Update `INPUT_DIR` with the path to your dataset.
   * Update `OUTPUT_DIR` with the directory for augmented data.
   * Update `MODEL_DIR` with the directory for saving models.

2. Submit the job to SLURM:

   ```bash
   sbatch script.sh
   ```

3. Output and error logs will automatically be saved as defined in the script:

   ```
   data-out-<username>-<jobid>.txt
   data-err-<username>-<jobid>.txt
   ```

---

## Example Script (`script.sh`)

```bash
#!/bin/bash
#SBATCH --job-name=data
#SBATCH --output=data-out-%u-%j.txt
#SBATCH --error=data-err-%u-%j.txt
#SBATCH --ntasks=1
#SBATCH --qos=1gpu
#SBATCH --partition=dgx1
#SBATCH --gpus=1

# Set up virtual environment
VENV_DIR=venv
echo "🔥 Job started on $(hostname)"
echo "📦 Setting up virtual environment..."

if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv $VENV_DIR
  source $VENV_DIR/bin/activate
  echo "📦 Installing requirements..."
  pip install --upgrade pip
  pip install -r requirements.txt
else
  echo "✅ Virtual environment already exists"
  source $VENV_DIR/bin/activate
fi

# Data Augmentation
echo "🚀 Running augmentation..."
export INPUT_DIR=/path/to/your/raw-dataset
export OUTPUT_DIR=/path/to/save/augmented-dataset
python3 scripts/augment.py --input_dir $INPUT_DIR --output_dir $OUTPUT_DIR

# Training
echo "🚀 Starting training..."
export DATA_DIR=$OUTPUT_DIR
export MODEL_DIR=/path/to/save/models
python3 scripts/train.py

# Keep GPU alive (optional)
echo "🔄 Training complete. Keeping GPU reservation alive until job timeout..."
while true; do sleep 1; done
```

---

## Dataset Preparation

The dataset is **not included in this repository** due to privacy concerns.
To run this project, you need to prepare your own dataset and set its path in `script.sh`.

Expected structure:

```
dataset/
  class1/
  class2/
    ...
```

---

## Notes

* This project should **only be run on a SLURM-managed GPU cluster**.
* Logs will be saved in files like `data-out-*.txt` and `data-err-*.txt`.
* You may adjust **GPU count, partition, or QoS** by editing the `#SBATCH` directives.
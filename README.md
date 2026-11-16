# Clone repository
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd "KYC Deepfake Detection"

# Create environments
py -3.12 -m venv visual_env
py -3.13 -m venv rppg_env313
py -3.13 -m venv agent3_env

# Install Visual Agent dependencies
.\visual_env\Scripts\python.exe -m pip install -r requirements\visual.txt

# Install rPPG dependencies
.\rppg_env313\Scripts\python.exe -m pip install -r requirements\rppg.txt

# Install Capture Integrity dependencies
.\agent3_env\Scripts\python.exe -m pip install -r requirements\capture_integrity.txt
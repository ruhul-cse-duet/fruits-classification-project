## Fruits Classification Streamlit App

Streamlit interface for a custom CNN (ResNet-style) that predicts 109 fruit categories from the Fruits 360 dataset lineage. The project ships with pretrained weights (`model/resnet_Model.pth`) and a polished UI optimized for demos or quick experiments.

## Apps link below
https://fruits-classification-system.streamlit.app/

### Features
- 109-label classifier with probability output (model cached on first use).
- Modern Streamlit UI with custom CSS theme.
- CPU default, CUDA-aware if available.
- Ready-to-run Docker image and deployment instructions.

### Project Layout
```
App.py                     # Streamlit entrypoint
assets/style.css           # Custom styling
model/resnet_Model.pth     # Pretrained weights (keep with repo or LFS)
src/custom_resnet.py       # Model definition + inference helpers
Codes/fruits-resnet.ipynb  # Training notebook (reference)
requirements.txt           # Python deps
Dockerfile                 # Container build
runtime.txt                # Streamlit Cloud/Heroku style runtime pin
```

### Local Setup
```bash
python -m venv .venv && source .venv/bin/activate  # or Scripts\activate on Windows
pip install --upgrade pip
pip install -r requirements.txt
streamlit run App.py
```

### Docker Usage
```bash
docker build -t fruits-classifier .
docker run --rm -p 8501:8501 fruits-classifier
# open http://localhost:8501
```

Helper scripts (Linux/macOS WSL):
```bash
chmod +x scripts/*.sh
scripts/run_app.sh                      # streamlit run App.py
IMAGE_NAME=fruits-classifier scripts/build_and_run_docker.sh
```

### GitHub Deployment Checklist
1. Initialize repo and commit sources (consider Git LFS for `model/resnet_Model.pth` if >100 MB).
2. Push to GitHub.
3. (Optional) Add `.github/workflows/docker.yml` that runs `docker build`/`docker push`.
4. Deploy to Streamlit Cloud/Render/Fly.io by referencing the GitHub repo or Docker image.

### Notes
- Update `class_labels` in `App.py` if you fine-tune on a different dataset.
- `requirements.txt` pins GPU-ready Torch; for CPU-only images you may swap to `torch==2.2.2` + `torchvision==0.17.2`.
- For production, move secrets (analytics, API keys) into environment variables and consume inside `App.py`.

Questions or improvements? PRs welcome!

### Author
[Md Ruhul Amin](https://www.linkedin.com/in/ruhul-duet-cse/);  Email: ruhul.cse.duet@gmail.com

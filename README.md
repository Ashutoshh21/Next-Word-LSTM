# 🕵️‍♂️ Sherlock Holmes Next-Word Predictor (PyTorch LSTM)

![Gradio Web UI](screenshots/gradio-ui.png)

A modular, end-to-end sequence language model built from scratch using **PyTorch** and deployed locally via an interactive **Gradio** web interface. The network is trained on Arthur Conan Doyle's *The Adventures of Sherlock Holmes* to predict succeeding tokens based on historical sequence contexts.

## 🚀 Key Engineering & Architecture Highlights
- **Framework Architecture:** Designed utilizing PyTorch Core blocks (`nn.Embedding`, `nn.LSTM`, `nn.Linear`).
- **Dynamic Pre-Padding:** Engineered an expanding sequence window preprocessing routine using custom left-padding to enforce uniform input vector sizing without disrupting sequential dependencies.
- **Hardware Acceleration:** Implemented a multi-backend hardware check natively supporting Apple Silicon **MPS (Metal Performance Shaders)** for optimized local GPU execution on Mac M-series chips.
- **Inference Optimization:** 
  - Reduced text decoding execution from a loose \(O(N)\) list-reconstruction loop to an instantaneous constant-time \(O(1)\) cached inverse lookup table.
  - Utilized **In-Place Tensor Operations (`/=`)** during temperature scaling to minimize runtime heap memory allocation overhead.
- **Sampling Mechanics:** Eliminated structural dead-end text loops (the "Deadly Triplet Loop") by replacing traditional Greedy Search (`torch.argmax`) with **Temperature-Scaled Multinomial Sampling**.

## 🛠️ Project Structure
```text
Next-word-LSTM/
 ├── Dataset/          # Raw text corpus source files (Sherlock Holmes)
 ├── app/              # Dedicated production app directory housing the Gradio script
 │    └── app.py       # Live dashboard execution logic
 ├── models/           # Vocabulary index dictionary (vocab.pkl) and model weights (.pth)
 ├── notebook/         # Google Colab experimentation logs and hyperparameter graphs
 ├── screenshots/      # Application interface assets for visual documentation
 │    └── gradio-ui    # Live preview image of the web interface
 ├── .gitignore        # Safe version control filter mapping
 └── README.md         # Engineering documentation and run guides
```

## 💻 How to Run Locally

1. Clone the repository to your machine:
   ```bash
   git clone <your-repository-link>
   cd Next-word-LSTM
   ```

2. Install the required deep learning and UI dependencies:
   ```bash
   pip install gradio torch
   ```

3. Launch the local web server from the project root directory:
   ```bash
   python app/app.py
   ```
   *Note: Relative pathing remains clean because the operational execution context starts right from the repository root.*

import os
import re
import torch
import torch.nn as nn
import pickle
import gradio as gr
import torch.nn.functional as F

MAXLEN = 18
VOCAB_SIZE = 8592

# 1. Multi-Platform Device Configurations 
if torch.cuda.is_available():
    DEVICE = torch.device('cuda')  # Windows/Linux Dedicated GPU
elif torch.backends.mps.is_available():
    DEVICE = torch.device('mps')   # Apple Silicon M1/M2/M3 GPU Acceleration
else:
    DEVICE = torch.device('cpu')   # Default

VOCAB_PATH = os.path.join("models", "vocab.pkl")
WEIGHTS_PATH = os.path.join("models", "sherlock_lstm_weights.pth")

class MyLSTM(nn.Module):
    def __init__(self, VOCAB_SIZE):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, 128)
        self.lstm = nn.LSTM(128, 256, batch_first=True)
        self.linear = nn.Linear(256, VOCAB_SIZE)

    def forward(self, input):
        x = self.embedding(input)
        hidden3d, (H1, c1) = self.lstm(x)
        # Slicing the last token output step cleanly
        output = self.linear(hidden3d[:, -1, :])
        return output

# Load vocab dictionaries safely
with open(VOCAB_PATH, 'wb' if not os.path.exists(VOCAB_PATH) else 'rb') as f:
    vocab = pickle.load(f)

# Reverse lookup dictionary
idx_to_word = {idx: word for word, idx in vocab.items()}

# Model instantiation and weight weights mapping
model = MyLSTM(VOCAB_SIZE)
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

def text_to_indices(sentence, vocab):
    return [vocab.get(word, 0) for word in sentence.split()]

def next_word_predict_ui(sentence, temp=0.5):
    if not sentence.strip():
        return 'Please Enter a Valid Sentence!'
    
    sentence_cleaned = re.sub(r'[^a-z\s]', '', sentence.lower())
    num_sentence = text_to_indices(sentence_cleaned, vocab)

    # Padding calculation loop
    if len(num_sentence) < MAXLEN:
        num_sentence = [0] * (MAXLEN - len(num_sentence)) + num_sentence
    else: 
        num_sentence = num_sentence[-MAXLEN:]


    num_sentence_tensor = torch.tensor(num_sentence, dtype=torch.long).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(num_sentence_tensor)
        # Optimized in-place division operator mapping
        output /= max(float(temp), 0.01) 
        probabilities = F.softmax(output, dim=1)  
        index = torch.multinomial(probabilities, num_samples=1).item()

    predicted_word = idx_to_word.get(index, '<unk>')  
    return f'{sentence.strip()} {predicted_word}'

# Launch UI Blocks
with gr.Blocks(title=' Sherlock Holmes Next Word Predictor ') as demo:
    gr.Markdown('# Sherlock Holmes Next Word Predictor ')
    gr.Markdown("Type a text fragment below to guess the next logical word in Arthur Conan Doyle's native literary style.")

    with gr.Row():
        with gr.Column():
            input_text = gr.Textbox(
                label='Enter Your Text prompt',
                placeholder="eg: I won't worry if I don't", 
                lines=2
            )
            temp_slider = gr.Slider(  
                minimum=0.1,
                maximum=0.8,
                value=0.5,
                step=0.1,
                label="Creativity Temperature (Lower = Safer, Higher = Riskier)"
            )
            submit_btn = gr.Button("Predict Next Word", variant='primary') 

        with gr.Column():
            output_box = gr.Textbox(
                label='Your Predicted Word ', 
                interactive=False
            )

    submit_btn.click(
        fn=next_word_predict_ui,
        inputs=[input_text, temp_slider],  
        outputs=output_box
    )

# Launch local host pipeline
if __name__ == "__main__":
    demo.launch()

# Building a Decoder-Only Transformer (GPT) from Scratch

This project implements a decoder-only transformer language model (GPT-style) from scratch using PyTorch. The implementation includes all core components of the transformer architecture: multi-head self-attention, feed-forward networks, positional embeddings, and a complete training pipeline.

**Note**: This implementation is not "vibe code"—each line was written thoughtfully and line by line with careful consideration of the underlying concepts and architecture.

## Overview

A decoder-only transformer is a type of neural network architecture that has become the foundation for modern large language models like GPT. Unlike encoder-decoder transformers (used in translation tasks), decoder-only models are designed for autoregressive language modeling—predicting the next token in a sequence given the previous tokens.
![WhatsApp Image 2026-01-21 at 15 42 02](https://github.com/user-attachments/assets/930fe377-bf52-4786-a09a-ce6147488d0b)

### Key Characteristics

- **Autoregressive**: Generates text one token at a time, using previously generated tokens as context
- **Causal Masking**: Uses masked self-attention to ensure tokens can only attend to previous positions
- **Stacked Blocks**: Multiple transformer blocks are stacked to create deep representations
- **Position-Aware**: Uses positional embeddings to understand token order

## Architecture Components

### 1. Token and Position Embeddings

The model converts discrete token indices into continuous vector representations:
- **Token Embeddings**: Maps each character/token to a dense vector
- **Position Embeddings**: Adds positional information to help the model understand sequence order

```python
token_em = self.token_embedding_table(idx)  # (B, T, n_embed)
pos_em = self.position_embedding_table(torch.arange(T))  # (T, n_embed)
x = token_em + pos_em  # Combined embeddings
```

### 2. Multi-Head Self-Attention

Self-attention allows each token to attend to all previous tokens in the sequence:

- **Query (Q)**: "What am I looking for?"
- **Key (K)**: "What do I contain?"
- **Value (V)**: "What information do I have to share?"

The attention mechanism computes:
1. Affinity scores: `wei = Q @ K^T / sqrt(head_size)`
2. Causal masking: Prevents attending to future tokens
3. Softmax normalization: Converts scores to probabilities
4. Weighted aggregation: `out = wei @ V`

**Multi-head attention** runs multiple attention mechanisms in parallel, allowing the model to focus on different aspects of the relationships between tokens.

### 3. Feed-Forward Network

A two-layer MLP with ReLU activation that processes each token independently:
```python
FFN(x) = Linear(ReLU(Linear(x, 4*n_embed)), n_embed)
```

### 4. Transformer Block

Each block combines attention and feed-forward with residual connections:
```python
x = x + self.sa_heads(x)  # Self-attention with residual
x = x + self.ffwd(x)      # Feed-forward with residual
```

### 5. Language Model Head

A linear layer that projects the hidden representations to vocabulary logits for next-token prediction.

## Project Structure

- **GPT.ipynb**: Main implementation of the decoder-only transformer
- **bigram.ipynb**: Simple bigram language model baseline for comparison

## Implementation Details

### Model Configuration

- **Vocabulary Size**: 65 characters (from Tiny Shakespeare dataset)
- **Embedding Dimension**: 32
- **Block Size**: 8 (context window)
- **Number of Heads**: 4
- **Number of Blocks**: 4
- **Batch Size**: 32

### Training

The model is trained on the Tiny Shakespeare dataset using:
- **Loss Function**: Cross-entropy loss
- **Optimizer**: AdamW with learning rate 1e-3
- **Training Split**: 90% training, 10% validation

### Generation

Text generation is performed autoregressively:
1. Start with an initial token (or sequence)
2. Forward pass through the model
3. Sample next token from the probability distribution
4. Append to sequence and repeat

## Usage

### Running the Notebook

1. Open `GPT.ipynb` in Jupyter/Colab
2. The notebook will:
   - Download the Tiny Shakespeare dataset
   - Build character-level tokenizers
   - Initialize the transformer model
   - Train the model
   - Generate sample text

### Key Functions

**Training:**
```python
xb, yb = get_batch('train')  # Get batch of training data
logits, loss = m(xb, yb)     # Forward pass
loss.backward()              # Backward pass
optimizer.step()             # Update weights
```

**Generation:**
```python
idx = torch.zeros((1, 1), dtype=torch.long)  # Start token
generated = m.generate(idx, max_new_tokens=100)
text = decoder(generated[0].tolist())  # Decode to text
```

## Understanding the Architecture

### Why Decoder-Only?

Decoder-only transformers are ideal for language modeling because:
- They naturally model sequential dependencies
- Causal masking ensures autoregressive generation
- Simpler than encoder-decoder architectures for generation tasks
- Scales well with more parameters and data

### Attention Mechanism

The self-attention mechanism is the core innovation:
- **Scaled Dot-Product Attention**: Prevents attention scores from becoming too large
- **Causal Masking**: Ensures tokens only see previous context (not future tokens)
- **Multi-Head**: Allows the model to attend to different types of relationships simultaneously

### Residual Connections

Residual connections (skip connections) help with:
- Gradient flow during backpropagation
- Training deeper networks
- Preserving information through layers

## Extensions and Improvements

Potential enhancements to explore:
- **Layer Normalization**: Add normalization before/after attention and FFN
- **Dropout**: Regularization to prevent overfitting
- **Larger Models**: Increase embedding dimension, number of heads, and blocks
- **Learning Rate Scheduling**: Use cosine annealing or warmup
- **Better Tokenization**: Switch to subword tokenization (BPE, SentencePiece)
- **Gradient Clipping**: Stabilize training for larger models

## References

- [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY) - Andrej Karpathy's comprehensive video tutorial on building GPT from scratch
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Original Transformer paper
- [Language Models are Unsupervised Multitask Learners](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) - GPT-2 paper
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) - Visual explanation of transformers

## License

This is an educational project for understanding transformer architectures from the ground up.

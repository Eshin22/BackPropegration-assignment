# Neural Network Backpropagation Implementation

A from-scratch implementation of backpropagation algorithm for prime number classification using a 4-layer neural network.

## Project Overview

This project implements a neural network that classifies 6-digit numbers as prime or composite. The implementation focuses on understanding the mathematical foundations of backpropagation without using any neural network frameworks.

### Problem Statement
- **Input**: 6-digit student ID numbers (each digit normalized to [0,1])
- **Output**: Binary classification (1 = prime, 0 = composite)
- **Architecture**: 4-layer feedforward network (6→64→32→16→1)
- **Objective**: Implement backpropagation to compute gradients

## Network Architecture

```
Input Layer (6 nodes) 
    ↓
Hidden Layer 1 (64 nodes, ReLU activation)
    ↓  
Hidden Layer 2 (32 nodes, ReLU activation)
    ↓
Hidden Layer 3 (16 nodes, ReLU activation)
    ↓
Output Layer (1 node, Sigmoid activation)
```

### Layer Details
| Layer | Input Size | Output Size | Activation | Parameters |
|-------|------------|-------------|------------|------------|
| Hidden 1 | 6 | 64 | ReLU | W₁(6×64), b₁(64) |
| Hidden 2 | 64 | 32 | ReLU | W₂(64×32), b₂(32) |
| Hidden 3 | 32 | 16 | ReLU | W₃(32×16), b₃(16) |
| Output | 16 | 1 | Sigmoid | W₄(16×1), b₄(1) |

## Files Structure

```
├── back-propagation-gradients.ipynb    # Main implementation notebook
├── W.csv                               # Pre-trained weights (provided)
├── b.csv                               # Pre-trained biases (provided)  
├── dw_220165.csv                       # Computed weight gradients
├── db_220165.csv                       # Computed bias gradients
├── dw_123456.csv                       # Test case gradients
├── db_123456.csv                       # Test case gradients
└── README.md                           # This file
```

## Mathematical Formulation

### Forward Propagation
```
z₁ = x·W₁ + b₁,  a₁ = ReLU(z₁)
z₂ = a₁·W₂ + b₂, a₂ = ReLU(z₂)  
z₃ = a₂·W₃ + b₃, a₃ = ReLU(z₃)
z₄ = a₃·W₄ + b₄, ŷ = σ(z₄)
```

### Backpropagation
Starting from output layer, gradients are computed using chain rule:
```
∂L/∂z₄ = ŷ - y
∂L/∂W₄ = a₃ᵀ · ∂L/∂z₄
∂L/∂b₄ = ∂L/∂z₄

∂L/∂a₃ = ∂L/∂z₄ · W₄ᵀ  
∂L/∂z₃ = ∂L/∂a₃ ⊙ ReLU'(z₃)
∂L/∂W₃ = a₂ᵀ · ∂L/∂z₃
∂L/∂b₃ = ∂L/∂z₃
```
(Pattern continues for remaining layers)

## Implementation Details

### Key Functions

#### Activation Functions
```python
def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def relu_derivative(z):
    return (z > 0).astype(float)
```

#### Forward Pass
```python
def forward_pass(x, W1, b1, W2, b2, W3, b3, W4, b4):
    # Layer-by-layer computation with caching
    # Returns prediction and intermediate values
```

#### Backward Pass  
```python
def backward_pass(y_true, cache, W2, W3, W4):
    # Gradient computation using chain rule
    # Returns gradients for all parameters
```

### Input Preprocessing
- Split 6-digit number into individual digits
- Normalize each digit by dividing by 9
- Example: `220165 → [2/9, 2/9, 0/9, 1/9, 6/9, 5/9]`

## Usage

### Prerequisites
```python
import numpy as np
import pandas as pd
```

### Running the Code

1. **Load the notebook**:
   ```bash
   jupyter notebook back-propagation-gradients.ipynb
   ```

2. **Execute cells sequentially** to:
   - Load weight and bias data
   - Set up the network architecture
   - Run forward and backward passes
   - Generate gradient files

3. **Input your student ID**:
   ```python
   student_id = "220165"  # Replace with your ID
   ```

4. **Generated outputs**:
   - `dw_{student_id}.csv`: Weight gradients
   - `db_{student_id}.csv`: Bias gradients

### Test Cases

The implementation includes validation against known correct gradients:
- **Test ID**: `123456`
- **Your ID**: `220165`
- Both cases use ground truth label `y = 0`

## Output Format

### Gradient Files
- **Format**: CSV without headers
- **Precision**: 16 decimal places (np.float32)
- **Structure**: Matches original W.csv and b.csv layout
- **NaN handling**: Preserved for unused positions

### File Specifications
- Weight gradients: Same dimensions as corresponding weight matrices
- Bias gradients: Same dimensions as corresponding bias vectors
- Delimiter: Comma (`,`)

## Validation

### Correctness Check
1. Run implementation on test case `123456`
2. Compare output with provided `true_dw_123456.csv` and `true_db_123456.csv`
3. Use evaluation script to verify accuracy

### Expected Output
- Successful gradient computation for all layers
- Proper handling of ReLU derivatives (0 for negative, 1 for positive)
- Correct matrix dimensions throughout backpropagation

## Key Implementation Insights

### Gradient Flow
- **Output layer**: Direct computation from prediction error
- **Hidden layers**: Chain rule application with activation derivatives
- **ReLU derivative**: Binary mask based on forward pass values

### Matrix Operations
- **Weight gradients**: Outer product of layer inputs and error signals
- **Bias gradients**: Direct error signal propagation
- **Error propagation**: Matrix multiplication with transposed weights

### Numerical Considerations
- Use `np.float32` for consistent precision
- Handle potential numerical instabilities in sigmoid
- Preserve NaN values in gradient files as specified

## Troubleshooting

### Common Issues
1. **Dimension mismatch**: Check weight matrix extraction indices
2. **Gradient explosion**: Verify activation function implementations  
3. **File format errors**: Ensure CSV format matches specifications
4. **Precision issues**: Use specified float format in saving

### Debug Tips
- Print intermediate shapes during forward/backward passes
- Verify gradient dimensions match parameter dimensions
- Check that ReLU derivatives are binary (0 or 1)
- Ensure proper handling of batch dimensions (even for single sample)

## Assignment Requirements Met

- ✅ Implementation without neural network libraries
- ✅ Correct backpropagation algorithm
- ✅ Proper gradient computation for all parameters
- ✅ CSV output format matching specifications
- ✅ Numerical precision (16 digits)
- ✅ Test case validation capability

## Author

**Student ID**: 220165  
**Course**: CS3630  
**Assignment**: Neural Network Backpropagation Implementation

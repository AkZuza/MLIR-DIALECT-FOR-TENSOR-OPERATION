// 06_mlp_forward.c — a complete 2-layer MLP forward pass:
//
//   hidden = relu(x @ W1 + b1)
//   output = sigmoid(hidden @ W2 + b2)
//
// Run:  python parse.py example/c/06_mlp_forward.c
//
//   x @ W1        = [1*0.5 + 2*1.0,  1*(-1.0) + 2*0.5]  = [2.5, 0.0]
//   + b1          = [2.6, 0.2]
//   relu          = [2.6, 0.2]
//   hidden @ W2   = [2.6*1.0 + 0.2*(-2.0)]              = [2.2]
//   + b2          = [2.5]
//   sigmoid(2.5)  = 0.924142
//
// Expected PROGRAM OUTPUT:
//   [ 0.924142 ]

float forward() {
    float x[1][2]  = {{1, 2}};

    float W1[2][2] = {{0.5, -1.0}, {1.0, 0.5}};
    float b1[1][2] = {{0.1, 0.2}};

    float W2[2][1] = {{1.0}, {-2.0}};
    float b2[1][1] = {{0.3}};

    float hidden[1][2] = relu(matmul(x, W1) + b1);
    float output[1][1] = sigmoid(matmul(hidden, W2) + b2);
    return output;
}

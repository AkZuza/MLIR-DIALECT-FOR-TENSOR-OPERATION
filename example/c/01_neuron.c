// 01_neuron.c — single neuron forward pass with infix expressions
// Run:  python parse.py example/c/01_neuron.c
//
//   output = relu(input * weight) + bias
//          = relu(2.0 * 1.5) + 0.5
//          = 3.5
//
// The compiler constant-folds the multiplication at compile time and,
// when a relu directly follows an add, fuses them into add_relu.
//
// Expected PROGRAM OUTPUT:
//   3.500000

float forward() {
    float input  = 2.0;
    float weight = 1.5;
    float bias   = 0.5;
    return relu(input * weight) + bias;
}

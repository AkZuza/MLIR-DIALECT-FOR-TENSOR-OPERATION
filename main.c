// main.c
// ------
// Source program in a restricted C subset.
// Run:  python parse.py main.c
//
// Supported statements (one per line, in order):
//   float <name> = <number>;           constant
//   float <name> = add(<a>, <b>);      addition
//   float <name> = sub(<a>, <b>);      subtraction
//   float <name> = mul(<a>, <b>);      multiplication
//   float <name> = div(<a>, <b>);      division
//   float <name> = relu(<x>);          max(x, 0)
//   float <name> = sigmoid(<x>);       1 / (1 + exp(-x))
//   return <name>;
//
// The function must be named forward() and return float.

float forward() {
    float inp    = 2.0;
    float weight = 1.5;
    float bias   = 0.5;
    float product   = mul(inp, weight);
    float activated = relu(product);
    float output    = add(activated, bias);
    return output;
}

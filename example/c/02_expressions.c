// 02_expressions.c — operator precedence, parentheses, unary minus,
// inline literals, and variable reassignment.
// Run:  python parse.py example/c/02_expressions.c
//
//   y = -x * 2.0 + 10.0        = -3*2 + 10        = 4.0
//   y = y / (1.0 + 1.0)        = 4/2              = 2.0
//   s = sigmoid(y - 2.0)       = sigmoid(0)       = 0.5
//   return s * 8.0 + y         = 0.5*8 + 2        = 6.0
//
// Expected PROGRAM OUTPUT:
//   6.000000

float forward() {
    float x = 3.0;
    float y = -x * 2.0 + 10.0;
    y = y / (1.0 + 1.0);
    float s = sigmoid(y - 2.0);
    return s * 8.0 + y;
}

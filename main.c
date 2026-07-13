// main.c
// ------
// Source program in a restricted C subset.
// Run:  python parse.py main.c
//
// The frontend supports traditional C expressions and matrices:
//   float x = a * b + c;                     infix arithmetic with precedence
//   float y = relu(x * 2.0) - 1.0;           parentheses, calls, literals
//   x = x / 2.0;                             reassignment
//   float A[2][3] = {{1, 2, 3},{4, 5, 6}};   matrix declarations
//   float B[3][2] = transpose(A);            transpose
//   float C[2][2] = matmul(A, B);            matrix multiplication
//   float D[2][2] = relu(C * 0.5 + 1.0);     elementwise + scalar broadcast
//   return D;                                scalar or matrix return
//
// Legacy call forms add(a,b), sub(a,b), mul(a,b), div(a,b) still work.
// More examples: example/c/*.c

float forward() {
    float input  = 2.0;
    float weight = 1.5;
    float bias   = 0.5;
    return relu(input * weight) + bias;
}

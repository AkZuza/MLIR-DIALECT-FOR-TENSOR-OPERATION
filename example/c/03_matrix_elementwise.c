// 03_matrix_elementwise.c — elementwise matrix arithmetic with broadcast.
// Run:  python parse.py example/c/03_matrix_elementwise.c
//
//   sum    = A + B          = {{11, 18}, {27, 44}}      (elementwise)
//   scaled = sum * 0.5      = {{5.5, 9}, {13.5, 22}}    (scalar broadcast)
//   r      = relu(A * B)    = relu({{10,-40},{-90,160}})
//                           = {{10, 0}, {0, 160}}
//   return scaled + r       = {{15.5, 9}, {13.5, 182}}
//
// Expected PROGRAM OUTPUT:
//   [ 15.500000  9.000000 ]
//   [ 13.500000  182.000000 ]

float forward() {
    float A[2][2] = {{1, -2}, {-3, 4}};
    float B[2][2] = {{10, 20}, {30, 40}};
    float sum[2][2]    = A + B;
    float scaled[2][2] = sum * 0.5;
    float r[2][2]      = relu(A * B);
    return scaled + r;
}

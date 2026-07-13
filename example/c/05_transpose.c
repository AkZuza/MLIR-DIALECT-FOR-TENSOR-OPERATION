// 05_transpose.c — transpose feeding a matmul (Gram matrix A^T A).
// Run:  python parse.py example/c/05_transpose.c
//
//   A   (2x3)                     T = transpose(A)  (3x2)
//   | 1 2 3 |                     | 1 4 |
//   | 4 5 6 |                     | 2 5 |
//                                 | 3 6 |
//
//   T @ A  (3x3) = | 17 22 27 |
//                  | 22 29 36 |
//                  | 27 36 45 |
//
// Expected PROGRAM OUTPUT:
//   [ 17.000000  22.000000  27.000000 ]
//   [ 22.000000  29.000000  36.000000 ]
//   [ 27.000000  36.000000  45.000000 ]

float forward() {
    float A[2][3] = {{1, 2, 3}, {4, 5, 6}};
    float T[3][2] = transpose(A);
    return matmul(T, A);
}

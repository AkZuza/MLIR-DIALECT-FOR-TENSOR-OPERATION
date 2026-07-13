// 04_matmul.c — matrix multiplication returning a matrix.
// Run:  python parse.py example/c/04_matmul.c
//
//   A (2x3) @ B (3x2) -> C (2x2)
//
//   C = | 1*7 + 2*9 + 3*11    1*8 + 2*10 + 3*12 |   =  |  58   64 |
//       | 4*7 + 5*9 + 6*11    4*8 + 5*10 + 6*12 |      | 139  154 |
//
// Expected PROGRAM OUTPUT:
//   [ 58.000000  64.000000 ]
//   [ 139.000000  154.000000 ]

float forward() {
    float A[2][3] = {{1, 2, 3}, {4, 5, 6}};
    float B[3][2] = {{7, 8}, {9, 10}, {11, 12}};
    return matmul(A, B);
}

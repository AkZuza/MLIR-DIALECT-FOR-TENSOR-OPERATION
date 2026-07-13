// 07_vectors.c — 1-D vectors: elementwise math and scalar broadcast.
// Run:  python parse.py example/c/07_vectors.c
//
//   relu(v)          = [1, 0, 3, 0]
//   relu(v) * w      = [0.5, 0, 1.5, 0]
//   ... + 1.0        = [1.5, 1, 2.5, 1]
//
// Expected PROGRAM OUTPUT:
//   [ 1.500000  1.000000  2.500000  1.000000 ]

float forward() {
    float v[4] = {1, -2, 3, -4};
    float w[4] = {0.5, 0.5, 0.5, 0.5};
    return relu(v) * w + 1.0;
}

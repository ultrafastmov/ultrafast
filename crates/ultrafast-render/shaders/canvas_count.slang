// Adds up how many tiles each painter was given (for tests).

[shader("compute")]
[numthreads(1, 1, 1)]
void ENTRY_POINT() {
    for (uint k = 0; k < PAINTERS * n_runs(); k++) {
        B3[k / n_runs()] += uint(B1[at_groups() + k * 3]);
    }
}

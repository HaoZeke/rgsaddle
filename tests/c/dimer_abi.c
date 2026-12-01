/* Dimer primitive ABI tests against librgsaddle.so. */
#include "rgsaddle.h"
#include "main_abi_contract.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int fail(const char *msg) {
  fprintf(stderr, "FAIL: %s\n", msg);
  return 1;
}

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      return fail(msg);                                                       \
    }                                                                          \
  } while (0)

static int rotational_edges(void) {
  double g0[2] = {1.0, 0.0};
  double g1[2] = {0.0, 2.0};
  double orient[2] = {1.0, 0.0};
  double out[2] = {42.0, 42.0};
  int st = rgsaddle_dimer_rotational_force(2, g0, g1, orient, 2.0, NULL, NULL,
                                           -3, out);
  CHECK(st == RGSADDLE_OK, "classical status");
  CHECK(out[0] == 0.0 && out[1] == -2.0, "classical force");

  double aliased[2] = {0.0, 2.0};
  st = rgsaddle_dimer_rotational_force(2, g0, aliased, orient, 2.0, NULL, NULL,
                                       0, aliased);
  CHECK(st == RGSADDLE_OK, "alias status");
  CHECK(aliased[0] == 0.0 && aliased[1] == -2.0, "alias force");

  double nan_g[2] = {NAN, 0.0};
  out[0] = 42.0;
  out[1] = 42.0;
  st = rgsaddle_dimer_rotational_force(2, nan_g, g1, orient, 1.0, NULL, NULL, 0,
                                       out);
  CHECK(st == RGSADDLE_INVALID_PARAMETER, "nan gradient");
  CHECK(out[0] == 42.0 && out[1] == 42.0, "nan leaves output");

  double inf_g[2] = {INFINITY, 0.0};
  st = rgsaddle_dimer_rotational_force(2, g0, inf_g, orient, 1.0, NULL, NULL, 0,
                                       out);
  CHECK(st == RGSADDLE_INVALID_PARAMETER, "inf gradient");
  CHECK(out[0] == 42.0 && out[1] == 42.0, "inf leaves output");

  st = rgsaddle_dimer_rotational_force(0, NULL, NULL, NULL, 1.0, NULL, NULL, 0,
                                       NULL);
  CHECK(st == RGSADDLE_INVALID_PARAMETER, "n zero");
  st = rgsaddle_dimer_rotational_force(-1, NULL, NULL, NULL, 1.0, NULL, NULL, 0,
                                       NULL);
  CHECK(st == RGSADDLE_INVALID_PARAMETER, "n negative");
  st = rgsaddle_dimer_rotational_force(2, g0, g1, orient, 1.0, NULL, NULL, 0,
                                       NULL);
  CHECK(st == RGSADDLE_INVALID_PARAMETER, "null output");
  st = rgsaddle_dimer_rotational_force(2, NULL, g1, orient, 1.0, NULL, NULL, 0,
                                       out);
  CHECK(st == RGSADDLE_INVALID_PARAMETER, "null gradient");

  for (int i = 0; i < 3; ++i) {
    double sep = (i == 0) ? 0.0 : (i == 1) ? -2.0 : NAN;
    out[0] = 42.0;
    out[1] = 42.0;
    st = rgsaddle_dimer_rotational_force(2, g0, g1, orient, sep, NULL, NULL, 0,
                                         out);
    CHECK(st == RGSADDLE_INVALID_PARAMETER, "bad separation");
    CHECK(out[0] == 42.0 && out[1] == 42.0, "separation leaves output");
  }

  double huge[2] = {0.0, 0.0};
  double image[2] = {1.7976931348623157e+308, 0.0};
  double side[2] = {0.0, 1.0};
  out[0] = 42.0;
  out[1] = 42.0;
  st = rgsaddle_dimer_rotational_force(2, huge, image, side, 2.2250738585072014e-308,
                                       NULL, NULL, 0, out);
  CHECK(st == RGSADDLE_NON_FINITE, "overflow");
  CHECK(out[0] == 42.0 && out[1] == 42.0, "overflow leaves output");

  double mid[2] = {-1.5, -3.0};
  double far[2] = {-3.0, -6.0};
  double both[2] = {1.0, 1.0};
  double variance[2] = {1.0, 2.0};
  st = rgsaddle_dimer_rotational_force(2, mid, far, both, 1.0, variance, NULL, 0,
                                       out);
  CHECK(st == RGSADDLE_OK, "diagonal status");
  CHECK(out[0] == -1.0 && out[1] == 2.0, "diagonal force");

  double zero_axis[2] = {0.0, 0.0};
  double g_mid[2] = {-1.5, -2.0};
  double g_far[2] = {-3.0, -4.0};
  double column[2] = {0.0, 1.0};
  st = rgsaddle_dimer_rotational_force(2, g_mid, g_far, zero_axis, 1.0, NULL,
                                       column, 1, out);
  CHECK(st == RGSADDLE_OK, "basis status");
  CHECK(out[0] == 0.0 && out[1] == 4.0, "basis column");

  double columns[4] = {1.0, 0.0, 1.0, 0.0};
  st = rgsaddle_dimer_rotational_force(2, g_mid, g_far, zero_axis, 1.0, NULL,
                                       columns, 2, out);
  CHECK(st == RGSADDLE_OK && out[0] == 6.0 && out[1] == 0.0, "repeated basis");

  double dummy = 7.0;
  st = rgsaddle_dimer_rotational_force(2, g_mid, g_far, zero_axis, 1.0, NULL,
                                       &dummy, 0, out);
  CHECK(st == RGSADDLE_OK && out[0] == 0.0 && out[1] == 0.0, "zero columns");

  st = rgsaddle_dimer_rotational_force(2, g0, g1, orient, 2.0, NULL, NULL,
                                       INT64_MIN, out);
  CHECK(st == RGSADDLE_OK && out[0] == 0.0 && out[1] == -2.0,
        "null basis ignores columns");

  out[0] = 42.0;
  out[1] = 42.0;
  st = rgsaddle_dimer_rotational_force(2, g0, g1, orient, 2.0, NULL, &dummy, -1,
                                       out);
  CHECK(st == RGSADDLE_INVALID_PARAMETER, "negative columns");
  CHECK(out[0] == 42.0 && out[1] == 42.0, "negative columns untouched");

  st = rgsaddle_dimer_rotational_force(2, g0, g1, orient, 2.0, NULL, &dummy,
                                       INT64_MAX, out);
  CHECK(st == RGSADDLE_INVALID_PARAMETER, "column overflow");
  CHECK(out[0] == 42.0 && out[1] == 42.0, "overflow columns untouched");
  return 0;
}

int main(void) {
  if (rotational_edges()) {
    return 1;
  }
  printf("RGSADDLE_DIMER_ABI_OK\n");
  return 0;
}

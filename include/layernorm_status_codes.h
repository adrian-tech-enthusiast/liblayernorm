/*
  +----------------------------------------------------------------------+
  | Copyright 2026 Adrián Morelos                                        |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file layernorm_status_codes.h
 * @brief Every answer that the functions of liblayernorm give, and the sentence for each.
 */

#ifndef LAYERNORM_STATUS_CODES_H
#define LAYERNORM_STATUS_CODES_H

/**
 * What a call did, or why it refused. Compare it with a name:
 *
 *   if (layer_norm_forward(layer_norm, &pass) != LAYER_NORM_OK) { ... }
 *
 * After every answer but LAYER_NORM_OK, the arrays of the caller are as they were.
 */
enum layer_norm_status {

  /**
   * It is done.
   */
  LAYER_NORM_OK = 0,

  /**
   * A pointer is NULL where one is needed, a count is 0, or an array that the call writes shares
   * memory with another array of the call or with the LayerNorm.
   */
  LAYER_NORM_BAD_ARGUMENT = 1,

  /**
   * There is not enough memory.
   */
  LAYER_NORM_NO_MEMORY = 2,

  /**
   * No array can have so many numbers: it has PTRDIFF_MAX bytes at most. A count that went below 0
   * is one of these.
   */
  LAYER_NORM_TOO_LARGE = 3,
};

/**
 * Give the sentence for a status.
 *
 * @param enum layer_norm_status status
 *   The status.
 *
 * @return const char*
 *   A short English sentence, which stays valid. It is never NULL, also not for a number that is no
 *   status.
 */
const char* layer_norm_status_text(enum layer_norm_status status);

#endif // LAYERNORM_STATUS_CODES_H

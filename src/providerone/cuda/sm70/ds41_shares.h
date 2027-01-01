// SPDX-License-Identifier: Apache-2.0
// The mailbox of 128-byte lines (Half128Params, small_gather_launch.h) in which the linked GPUs of a half share the projections
// of a decode layer's rows: whose lines are where. The launches that use it follow one another on one stream and count its
// generation together, so a line that an older call left is older, whichever launch stored it. Each kernel has lines of its
// own, two parities of them: ds41_query.cu the first 2 kQueryLines, ds41_compress.cu the next 2 kCompressLines.
#pragma once

namespace ds41_shares {

constexpr int kShares = 4, kMaxRows = 64;         // a half's four GPUs compute a share each, a GPU by itself all of them
constexpr int kQueryLines = kMaxRows * kShares * 8, kCompressLines = kMaxRows * kShares * 9;     // of a parity
constexpr int kLines = kQueryLines + kCompressLines;

}  // namespace ds41_shares

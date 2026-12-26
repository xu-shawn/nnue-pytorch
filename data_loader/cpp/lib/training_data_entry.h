/*

Copyright 2020 Tomasz Sobczyk

Permission is hereby granted, free of charge,
to any person obtaining a copy of this software
and associated documentation files (the "Software"),
to deal in the Software without restriction,
including without limitation the rights to use, copy,
modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall
be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH
THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

*/

#pragma once

#include <algorithm>
#include <cstdio>
#include <cassert>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cassert>
#include <climits>
#include <ctime>
#include <tuple>
#include <cstdint>


#include "chess.h"
#include "arithmetic.h"


namespace binpack {
    struct TrainingDataEntry
    {
        chess::Position pos;
        chess::Move move;
        std::int16_t score;
        std::uint16_t ply;
        std::int16_t result;
        std::uint8_t source_kind = 0; // 0=BT4, 1=BT6, 2=LTC_UCI_CP, 3=TB_DTM, 4=SF_RAW_NNUE, 5=BT4 leela96

        // Exact Stockfish evaluate.cpp + uci.cpp inverse: uci_cp * ratio == raw_nnue
        [[nodiscard]] inline double sf_uci_to_raw_nnue_ratio() const
        {
            const int p = pos.piecesBB(chess::whitePawn).count() + pos.piecesBB(chess::blackPawn).count();
            const int n = pos.piecesBB(chess::whiteKnight).count() + pos.piecesBB(chess::blackKnight).count();
            const int b = pos.piecesBB(chess::whiteBishop).count() + pos.piecesBB(chess::blackBishop).count();
            const int r = pos.piecesBB(chess::whiteRook).count() + pos.piecesBB(chess::blackRook).count();
            const int q = pos.piecesBB(chess::whiteQueen).count() + pos.piecesBB(chess::blackQueen).count();
            const int mat_w = p + 3 * n + 3 * b + 5 * r + 9 * q;
            const double m = std::clamp(mat_w, 17, 78) / 58.0;
            const double a = (((-142.72052667 * m + 372.35176398) * m - 340.71073572) * m) + 415.23490212;
            const double mat_eval = 521.0 * p + 781.0 * n + 825.0 * b + 1276.0 * r + 2538.0 * q;
            const double mat_scale = 1.0 + mat_eval / 90649.0;
            return a / (100.0 * mat_scale);
        }

        [[nodiscard]] bool isValid() const
        {
            return pos.isMoveLegal(move);
        }

        [[nodiscard]] bool isCapturingMove() const
        {
            return pos.pieceAt(move.to) != chess::Piece::none() &&
                   pos.pieceAt(move.to).color() != pos.pieceAt(move.from).color(); // Exclude castling
        }

        // The win rate model returns the probability (per mille) of winning given an eval
        // and a game-ply. The model fits rather accurately the LTC fishtest statistics.
        std::tuple<double, double, double> win_rate_model() const {
           if (source_kind == 2 || source_kind == 4) {
               // Stockfish UCI normalized centipawns: 100 cp = 50% win rate, b/a ~ 0.215.
               double uci_cp = (source_kind == 2) ? double(score) : (double(score) / std::max(sf_uci_to_raw_nnue_ratio(), 1e-6));
               double x = std::clamp(uci_cp, -2000.0, 2000.0);
               double b = 21.5 * 1.5;
               double w = 1.0 / (1.0 + std::exp((100.0 - x) / b));
               double l = 1.0 / (1.0 + std::exp((100.0 + x) / b));
               double d = 1.0 - w - l;
               return std::make_tuple(w, l, d);
           }

           // The model captures only up to 240 plies, so limit input (and rescale)
           double m = std::min(240, int(ply)) / 64.0;

           // Coefficients of a 3rd order polynomial fit based on fishtest data
           // for two parameters needed to transform eval to the argument of a
           // logistic function.
           double as[] = {-3.68389304,  30.07065921, -60.52878723, 149.53378557};
           double bs[] = {-2.0181857,   15.85685038, -29.83452023,  47.59078827};
           double a = (((as[0] * m + as[1]) * m + as[2]) * m) + as[3];
           double b = (((bs[0] * m + bs[1]) * m + bs[2]) * m) + bs[3];

           // tweak wdl model, deviating from fishtest results,
           // but yielding improved training results
           b *= 1.5;

           // Transform eval to centipawns with limited range
           double x = std::clamp(double(100 * score) / 208, -2000.0, 2000.0);
           double w = 1.0 / (1 + std::exp((a - x) / b));
           double l = 1.0 / (1 + std::exp((a + x) / b));
           double d = 1.0 - w - l;

           // Return win, loss, draw rate in per mille (rounded to nearest)
           return std::make_tuple(w, l, d);
        }

        // how likely is end-game result with the current score?
        double score_result_prob() const {
           auto [w, l, d] = win_rate_model();
           if (result > 0)
               return w;
           if (result < 0)
               return l;
           return d;
        }

        [[nodiscard]] bool isInCheck() const
        {
            return pos.isCheck();
        }
    };


    [[nodiscard]] inline bool isContinuation(const TrainingDataEntry& lhs, const TrainingDataEntry& rhs)
    {
        return
            lhs.result == -rhs.result
            && lhs.ply + 1 == rhs.ply
            && lhs.pos.afterMove(lhs.move) == rhs.pos;
    }

    struct PackedTrainingDataEntry
    {
        unsigned char bytes[32];
    };

    [[nodiscard]] inline PackedTrainingDataEntry packEntry(const TrainingDataEntry& plain)
    {
        PackedTrainingDataEntry packed;

        auto compressedPos = plain.pos.compress();
        auto compressedMove = plain.move.compress();

        static_assert(sizeof(compressedPos) + sizeof(compressedMove) + 6 == sizeof(PackedTrainingDataEntry));

        std::size_t offset = 0;
        compressedPos.writeToBigEndian(packed.bytes);
        offset += sizeof(compressedPos);
        compressedMove.writeToBigEndian(packed.bytes + offset);
        offset += sizeof(compressedMove);
        std::uint16_t pr = plain.ply | (signedToUnsigned(plain.result) << 14);
        packed.bytes[offset++] = signedToUnsigned(plain.score) >> 8;
        packed.bytes[offset++] = signedToUnsigned(plain.score);
        packed.bytes[offset++] = pr >> 8;
        packed.bytes[offset++] = pr;
        packed.bytes[offset++] = plain.pos.rule50Counter() >> 8;
        packed.bytes[offset++] = plain.pos.rule50Counter();

        return packed;
    }

    [[nodiscard]] inline TrainingDataEntry unpackEntry(const PackedTrainingDataEntry& packed)
    {
        TrainingDataEntry plain;

        std::size_t offset = 0;
        auto compressedPos = chess::CompressedPosition::readFromBigEndian(packed.bytes);
        plain.pos = compressedPos.decompress();
        offset += sizeof(compressedPos);
        auto compressedMove = chess::CompressedMove::readFromBigEndian(packed.bytes + offset);
        plain.move = compressedMove.decompress();
        offset += sizeof(compressedMove);
        plain.score = unsignedToSigned((packed.bytes[offset] << 8) | packed.bytes[offset+1]);
        offset += 2;
        std::uint16_t pr = (packed.bytes[offset] << 8) | packed.bytes[offset+1];
        plain.ply = pr & 0x3FFF;
        plain.pos.setPly(plain.ply);
        plain.result = unsignedToSigned(pr >> 14);
        offset += 2;
        plain.pos.setRule50Counter((packed.bytes[offset] << 8) | packed.bytes[offset+1]);

        return plain;
    }

}
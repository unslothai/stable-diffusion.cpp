// A chunked QKV projection keeps one buffer per piece. Piece 0 is the shader's usual input; the
// others follow at FIRST_PIECE. ends[i] is the first token after piece i, offsets[i] the element
// offset of piece i + 1 minus its first token times the token stride. Unused pieces repeat the last.
#define SAGE_PIECES 6

layout(binding = FIRST_PIECE, std430) readonly buffer Piece1 {
    float piece1[];
};
layout(binding = FIRST_PIECE + 1, std430) readonly buffer Piece2 {
    float piece2[];
};
layout(binding = FIRST_PIECE + 2, std430) readonly buffer Piece3 {
    float piece3[];
};
layout(binding = FIRST_PIECE + 3, std430) readonly buffer Piece4 {
    float piece4[];
};
layout(binding = FIRST_PIECE + 4, std430) readonly buffer Piece5 {
    float piece5[];
};

#define SAGE_READ_PIECE(PC)                      \
    float read_piece(uint token, uint i) {       \
        if (token < PC.ends[1])                  \
            return piece1[PC.offsets[0] + i];    \
        if (token < PC.ends[2])                  \
            return piece2[PC.offsets[1] + i];    \
        if (token < PC.ends[3])                  \
            return piece3[PC.offsets[2] + i];    \
        if (token < PC.ends[4])                  \
            return piece4[PC.offsets[3] + i];    \
        return piece5[PC.offsets[4] + i];        \
    }

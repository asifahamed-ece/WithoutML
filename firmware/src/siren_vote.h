#pragma once
/* 3-of-4 block vote for the DSP detector: the same rule as the ML path
 * (VOTE_WINDOWS / VOTE_THRESH in main.c), so both are compared fairly. */
#include <stdbool.h>

#define SIREN_VOTE_WINDOWS 4
#define SIREN_VOTE_THRESH  3

typedef struct {
    int count;  /* blocks in the current window */
    int votes;  /* siren votes in the current window */
    int last_votes;
    bool siren; /* result of the last completed window */
} siren_vote_t;

static inline void siren_vote_reset(siren_vote_t *v)
{
    v->count = 0;
    v->votes = 0;
}

/* Add one block. Returns true when a window completes; see v->siren. */
static inline bool siren_vote_add(siren_vote_t *v, bool block_is_siren)
{
    v->votes += block_is_siren ? 1 : 0;
    if (++v->count < SIREN_VOTE_WINDOWS) {
        return false;
    }
    v->last_votes = v->votes;
    v->siren = v->votes >= SIREN_VOTE_THRESH;
    siren_vote_reset(v);
    return true;
}

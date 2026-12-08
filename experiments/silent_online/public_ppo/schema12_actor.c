/* The record stride is supplied by the Schema 12 Python binding. */
#define schema11_init schema12_init
#define schema11_blas_config schema12_blas_config
#define schema11_create schema12_create
#define schema11_destroy schema12_destroy
#define schema11_reset_embeddings schema12_reset_embeddings
#define schema11_forward schema12_forward
#define schema11_max_batch schema12_max_batch
#define schema11_pool_roles schema12_pool_roles
#define schema11_pack_weights schema12_pack_weights
#include "schema11_actor.c"

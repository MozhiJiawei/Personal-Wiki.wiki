                logger.info(f"q: {q.shape}, k: {k.shape}, v: {v.shape}, num_heads: {self.num_local_heads}, "
                            f"scale: {self.scaling}, attn_mask:{attn_mask.shape}, actual_seq_qlen:{actual_seq_qlen}, "
                            f"actual_seq_kvlen:{actual_seq_kvlen}")


e8c0e76e0fc3e44dae4bd217ff7d4765c776c933
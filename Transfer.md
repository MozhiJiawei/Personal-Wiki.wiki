                logger.info(f"q: {q.shape}, k: {k.shape}, v: {v.shape}, num_heads: {self.num_local_heads}, "
                            f"scale: {self.scaling}, attn_mask:{attn_mask.shape}, actual_seq_qlen:{actual_seq_qlen}, "
                            f"actual_seq_kvlen:{actual_seq_kvlen}")
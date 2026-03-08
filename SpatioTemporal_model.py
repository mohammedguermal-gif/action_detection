# this file contains the temporal model for action detection it uses x3d as the backbone and a transformer encoder for the temporal encoding finally a decoder for the action detection
# the decoder is a transformer decoder it takes as input learnable query tokens and the encoded temporal features and outputs the action detection logits
#the number of query tokens is the number of frames  we want to do prediction for in the video
#the input is a T_long,C,H,W and a T_work,C,H,W fused the number of learnable query tokens is the sum of the number of frames in the work memory
#the output is a T_work,num_classes


import torch
import torch.nn as nn
import torch.nn.functional as F
from x3d_model import *
from torchvision.models import vit_b_16
from transformer import TransformerEncoder, TransformerDecoder
from transformer.position_encoding import PositionalEncoding
from transformer.utils import layer_norm, generate_square_subsequent_mask
import transformer.transformer as tr
from normalized_linear import NormalizedLinear


class TemporalModel(nn.Module):

    def __init__(self,long_mem,short_mem,num_heads,drop_out,activation,num_classes):
        super(TemporalModel, self).__init__()

        self.long_mem = long_mem
        self.short_mem = short_mem
        
        self.long_memory_num_samples = self.long_mem
        self.long_enabled = self.long_memory_num_samples > 0
        '''if self.long_enabled:
            self.feature_head_long = build_feature_head(cfg)'''

        # Build work feature head
        self.work_memory_num_samples = self.short_mem
        self.work_enabled = self.work_memory_num_samples > 0
        '''if self.work_enabled:
            self.feature_head_work = build_feature_head(cfg)'''

        self.in_features = 2048

        self.d_model = self.in_features
        self.num_heads = num_heads
        self.dim_feedforward = self.in_features
        self.dropout = drop_out
        self.activation = activation
        self.num_classes = num_classes

        # Build position encoding
        self.use_v_n = False

        self.encoder_attention_type = 'dotproduct'
        self.decay_alpha = 1.0

        # Removed anticipation - doing online action detection

        # Build position encoding
        self.pos_encoding = PositionalEncoding(self.d_model, self.dropout)

        self.long_memory_use_pe = False
        self.work_memory_use_pe = True
        self.include_work = False
        self.include_work2 = False
        

        # Build LSTR encoder
        if self.long_enabled:
            self.enc_queries = nn.ModuleList()
            self.enc_modules = nn.ModuleList()
            self.ENC_MODULE = [[self.short_mem//2, 1, True], [self.long_mem, 2, True]]
            for i, param in enumerate(self.ENC_MODULE):
                if param[0] != -1:
                    self.enc_queries.append(nn.Embedding(param[0], self.d_model))
                    enc_layer = tr.TransformerDecoderLayer(
                        self.d_model, self.num_heads, self.dim_feedforward,
                        self.dropout, self.activation,
                        attention_type=self.encoder_attention_type if i == 0 else 'dotproduct',
                        decay_alpha=self.decay_alpha if i == 0 else 1.0)
                    self.enc_modules.append(tr.TransformerDecoder(
                        enc_layer, param[1], layer_norm(self.d_model, param[2])))
                else:
                    self.enc_queries.append(None)
                    enc_layer = tr.TransformerEncoderLayer(
                        self.d_model, self.num_heads, self.dim_feedforward,
                        self.dropout, self.activation,
                        attention_type=self.encoder_attention_type)
                    self.enc_modules.append(tr.TransformerEncoder(
                        enc_layer, param[1], layer_norm(self.d_model, param[2])))


        # Build LSTR decoder
        if self.long_enabled:
            param = [-1, 2, True]
            dec_layer = tr.TransformerDecoderLayer(
                self.d_model, self.num_heads, self.dim_feedforward,
                self.dropout, self.activation)
            self.dec_modules = tr.TransformerDecoder(
                dec_layer, param[1], layer_norm(self.d_model, param[2]))
        else:
            param = [-1, 2, True]
            dec_layer = tr.TransformerEncoderLayer(
                self.d_model, self.num_heads, self.dim_feedforward,
                self.dropout, self.activation)
            self.dec_modules = tr.TransformerEncoder(
                dec_layer, param[1], layer_norm(self.d_model, param[2]))

        # Build decode token (for anticipation)
       


        # Build classifier
        self.LSTR_DROPOUT_CLS = 0.0
        if self.LSTR_DROPOUT_CLS > 0:
            self.dropout_cls = nn.Dropout(self.LSTR_DROPOUT_CLS)
            if self.use_v_n:
                self.dropout_cls_v = nn.Dropout(self.LSTR_DROPOUT_CLS)
                self.dropout_cls_n = nn.Dropout(self.LSTR_DROPOUT_CLS)
        else:
            self.dropout_cls = None
        self.LSTR_FC_NORM = None
        if self.LSTR_FC_NORM:
            self.classifier = NormalizedLinear(self.d_model, self.num_classes)
        else:
            self.classifier = nn.Linear(self.d_model, self.num_classes)

      
        
        

    def forward(self, visual_inputs, memory_key_padding_mask=None):
        
        

        if self.long_enabled:
            # Compute long memories
            
            long_memories = visual_inputs[:, :self.long_memory_num_samples,:]
            batch_size = long_memories.shape[0]
            
            long_memories = long_memories.view(batch_size, -1, self.d_model).transpose(0, 1) #T,B,D
            

            if len(self.enc_modules) > 0:
                enc_queries = [
                    enc_query.weight.unsqueeze(1).repeat(1, long_memories.shape[1], 1)
                    if enc_query is not None else None
                    for enc_query in self.enc_queries
                ]

                
                if enc_queries[0] is not None:
                    long_memories = self.enc_modules[0](enc_queries[0], long_memories,
                                                        memory_key_padding_mask=memory_key_padding_mask)
                else:
                    long_memories = self.enc_modules[0](long_memories)
                for enc_query, enc_module in zip(enc_queries[1:], self.enc_modules[1:]):
                    if enc_query is not None:
                        long_memories = enc_module(enc_query, long_memories)
                    else:
                        long_memories = enc_module(long_memories)

        # Concatenate memories
        if self.long_enabled:
            memory = long_memories

        if self.work_enabled:
            # Compute work memories
            visual_inputs = visual_inputs[:, self.long_memory_num_samples:,:]
            work_memories = visual_inputs.view(batch_size, -1, self.d_model).transpose(0, 1) #T,B,D

            # Build mask
            mask = generate_square_subsequent_mask(
                work_memories.shape[0])
            mask = mask.to(work_memories.device)
            
            



            # Compute output
            if self.long_enabled:
                output = self.dec_modules(
                    work_memories,
                    memory=memory,
                    tgt_mask=mask,
                )
            else:
                output = self.dec_modules(
                    work_memories,
                    src_mask=mask,
                )
        #output = self.my_decmodules(init_queries,output)
        # Compute classification score
        score = self.classifier(output)
        
        # Apply sigmoid for multi-label classification
        score = torch.sigmoid(score)

        return score.transpose(0, 1)






class SpatioTemporalModel(nn.Module):
    def __init__(self, num_classes,work_memory_length, long_memory_length, num_heads, drop_out, activation):
        super(SpatioTemporalModel, self).__init__()
        self.num_classes = num_classes
        self.num_heads = num_heads
        self.drop_out = drop_out
        self.activation = activation
        self.work_memory_length = work_memory_length
        self.long_memory_length = long_memory_length
        self.spatial_model = self.init_x3d()
        self.temporal_model = TemporalModel(self.long_memory_length,self.work_memory_length,self.num_heads,self.drop_out,self.activation,self.num_classes)
        
    
    def init_x3d(self):
        BS = 16
        BS_UPSCALE = 2

        X3D_VERSION='M'
        x3d = generate_model(x3d_version=X3D_VERSION, n_classes=400, n_input_channels=3,
                                                dropout=0.5, base_bn_splits=1, task='loc')
        load_ckpt = torch.load('./x3d_multigrid_kinetics_fb_pretrained.pt')
        x3d.load_state_dict(load_ckpt['model_state_dict'],strict=False)
        x3d.replace_logits(self.num_classes)

        #x3d.replace_logits(self.output_verbs)
        return x3d



    def forward(self, fusion_visual_inputs):
        fusion_visual_inputs = self.spatial_model(fusion_visual_inputs)
        output = self.temporal_model(fusion_visual_inputs)
        return output
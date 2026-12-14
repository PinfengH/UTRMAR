import argparse
import math
import numpy as np
import pytest
import torch
from utrmar.common import read_fasta, parse_with_config
from utrmar.metrics import nearest_distances, kmer_correlation
from utrmar.model import RNAMARModel
from utrmar.generate import initial_tokens, load_generator
from utrmar.predictors.mrl_evaluator import CleanMRLRewardModel, load_clean_reward_from_checkpoint
from utrmar.training import compute_total_loss

torch.set_num_threads(1)


def small_model(**kwargs):
    return RNAMARModel(max_seq_len=8, hidden_dim=16, stage2_layers=1,
                       num_heads=2, head_hidden_dim=32, head_depth=1, dropout=0., **kwargs)


def test_distances_include_duplicates_and_handle_missing_lengths():
    np.testing.assert_allclose(nearest_distances(['AAAA','AAAA','AAAU']), [0,0,.25])
    assert math.isnan(nearest_distances(['AAA'], ['AAAA'])[0])
    np.testing.assert_allclose(nearest_distances(['AAAA','AAA']), [.25,.25])
    np.testing.assert_allclose(nearest_distances(['AAAA','AAAU'], ['AAAU','CCCC']), [.25,0])
    assert kmer_correlation(['AAAACCCC'], ['AAAACCCC']) == pytest.approx(1)


def test_config_cli_precedence_and_fasta_validation(tmp_path):
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,required=True)
    config=tmp_path/'c.json';config.write_text('{"n": 4}')
    assert parse_with_config(p,['--config',str(config),'--n','7']).n == 7
    fasta=tmp_path/'x.fa';fasta.write_text('>a\nACTG\n')
    assert read_fasta(fasta)==[('a','ACUG')]
    fasta.write_text('>a\nAX\n')
    with pytest.raises(ValueError):read_fasta(fasta)


@pytest.mark.parametrize('prediction_mode', ['diffusion','direct_categorical'])
@pytest.mark.parametrize('mask_sampling_mode', ['independent','base_balanced'])
def test_training_and_constrained_generation(prediction_mode,mask_sampling_mode):
    torch.manual_seed(3)
    model=small_model(prediction_mode=prediction_mode,mask_sampling_mode=mask_sampling_mode)
    ids=torch.tensor([[0,1,2,3,0,1,2,3],[3,2,1,0,3,2,1,0]])
    output=model(ids,torch.ones_like(ids,dtype=torch.bool))
    loss=compute_total_loss(output,.1);loss.backward()
    assert torch.isfinite(loss) and any(p.grad is not None for p in model.parameters())
    model.eval();fixed=initial_tokens([8,7],8,'CU','AC')
    result=model.generate(seq_lens=torch.tensor([8,7]),num_sampling_steps=2,initial_input_ids=fixed)
    for seq,n in zip(result['sequences'],[8,7]):
        assert len(seq)==n and seq.startswith('CU') and seq.endswith('AC')


@pytest.mark.parametrize('mode', ['single_step','standard_tfg'])
def test_guidance_preserves_fixed_tokens(mode):
    torch.manual_seed(1);model=small_model().eval()
    reward=CleanMRLRewardModel(small_model(),max_seq_len=8,dropout=0.,noise_std=0.).eval()
    for p in reward.parameters():p.requires_grad_(False)
    result=model.generate(seq_lens=torch.tensor([5]),num_sampling_steps=2,
        initial_input_ids=initial_tokens([5],8,'C','A'),reward_model=reward,
        guidance_enabled=True,guidance_scale=2,guidance_start_filled_fraction=0,
        guidance_teacher_probe_mode=mode,standard_tfg_future_rollout_steps=1)
    assert result['sequences'][0].startswith('C') and result['sequences'][0].endswith('A')


def test_portable_generator_and_evaluator_roundtrip(tmp_path):
    torch.manual_seed(4);model=small_model().eval()
    path=tmp_path/'g.pth';torch.save({'model':model.state_dict(),'model_config':model.get_config()},path)
    restored,_=load_generator(path,'cpu')
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in model.state_dict().items())
    reward=CleanMRLRewardModel(model,max_seq_len=8,dropout=0.,noise_std=0.).eval()
    path=tmp_path/'r.pth';torch.save({'model':reward.state_dict(),'reward_model_config':reward.get_config(),
        'generator_model_config':model.get_config(),'reward_mean':5.,'reward_std':2.},path)
    restored,mean,std,_=load_clean_reward_from_checkpoint(path)
    ids=torch.tensor([[0,1,2,3]]);mask=torch.ones_like(ids,dtype=torch.bool)
    torch.testing.assert_close(reward(ids,mask,add_noise=False),restored(ids,mask,add_noise=False),rtol=0,atol=0)
    assert (mean,std)==(5.,2.)

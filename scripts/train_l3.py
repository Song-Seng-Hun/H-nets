"""Pure three-level H-Net continuation, checkpointed stream, portable T4/local resume."""
from __future__ import annotations
import os
from pathlib import Path
CACHE = r'E:\AI-Assets\hf_cache' if os.name == 'nt' else '/content/hf_cache'
os.environ.setdefault('HF_HOME', CACHE)
os.environ.setdefault('HF_DATASETS_CACHE', str(Path(CACHE)/'datasets'))
os.environ.setdefault('HF_HUB_CACHE', str(Path(CACHE)/'hub'))
import argparse
import copy
import gc
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import asdict
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from hnets.model import HierarchicalHNetLM,PRESETS,apply_weight_programming,expand_hierarchical_checkpoint,inspect_hierarchical_chunks
from hnets.optim import NorMuonAdamW,amp_dtype_for,mom_warmup_val,wsd_lr_mult
from scripts.train_l1 import EVAL_TEXTS,encode_utf8,decode_utf8,save_checkpoint_atomic,set_seed
from scripts.train_qwen35 import CheckpointWikiStream,rng_state,restore_rng


def load_stream_flexible(stream,state):
    """Keep article cursor; deliberately discard unread buffered tokens on geometry change."""
    state=copy.deepcopy(state)
    changed=(state['seq_len']!=stream.seq_len or state['batch_size']!=stream.batch_size)
    discarded=state['buffer'] if changed else []
    if changed:
        state['buffer']=[]
        state['seq_len'],state['batch_size']=stream.seq_len,stream.batch_size
    stream.load_state_dict(state)
    return dict(geometry_changed=changed,buffer_tokens_discarded=len(discarded),
                buffer_bytes_discarded=sum(0<=v<=255 for v in discarded),rows=stream.rows,epochs=stream.epochs)


@torch.no_grad()
def transplant_bridges(model,src):
    outer,inner=model.body,model.body.inner
    records={}
    # Balance singular values; keep one complementary factor nonzero so the
    # additional384directions can receive gradients without changing products.
    for label,source,left,right,free_left in (
        ('up',src['body.up_proj.weight'],inner.up_proj.weight,outer.up_proj.weight,True),
        ('down',src['body.down_proj.weight'],outer.down_proj.weight,inner.down_proj.weight,False)):
        u,s,vh=torch.linalg.svd(source.double(),full_matrices=False)
        rank=len(s);root=s.sqrt()
        if left.shape[1]!=right.shape[0] or left.shape[1]<rank:
            raise ValueError('Bridge width cannot preserve source rank')
        if free_left:
            complement=left[:,rank:].double()
            complement=complement-u@(u.T@complement)
            q=torch.linalg.qr(complement,mode='reduced').Q*root.mean()
            left.zero_();right.zero_()
            left[:,:rank].copy_((u*root).to(left));right[:rank].copy_((root[:,None]*vh).to(right))
            left[:,rank:].copy_(q.to(left))
        else:
            complement=right[rank:].T.double()
            complement=complement-vh.T@(vh@complement)
            q=torch.linalg.qr(complement,mode='reduced').Q.T*root.mean()
            left.zero_();right.zero_()
            left[:,:rank].copy_((u*root).to(left));right[:rank].copy_((root[:,None]*vh).to(right))
            right[rank:].copy_(q.to(right))
        delta=(left.float()@right.float())-source.float()
        error=float(delta.abs().max());relative=float(delta.norm()/source.float().norm())
        if error>=1e-5:raise RuntimeError(f'SVD bridge reconstruction failed:{label}:{error}')
        records[label]=dict(rank=rank,intermediate=left.shape[1],max_abs=error,relative_norm=relative)
    return records


def build_model(args,device):
    cfg=copy.deepcopy(PRESETS['3L_150M_384'])
    cfg.use_attnres=True
    cfg.sigreg_num_slices=64
    cfg.use_grad_checkpoint=args.grad_checkpoint
    model=HierarchicalHNetLM(cfg)
    wp=apply_weight_programming(model,use_haar_v=True)
    ckpt=torch.load(args.init_ckpt,map_location='cpu',weights_only=False)
    src=ckpt['model']
    report=expand_hierarchical_checkpoint(model,src,near_identity_new_stages=True)
    dst=model.state_dict()
    bridge=('body.up_proj.','body.down_proj.','body.bottleneck_')
    outer_equal=center_equal=0
    for n,p in model.named_parameters():
        if n.startswith('body.inner.inner.'):
            key='body.inner.'+n[len('body.inner.inner.'):]
            assert key in src and torch.equal(dst[n],src[key]),f'Center transfer mismatch:{n}'
            center_equal+=1
        elif not n.startswith('body.inner.') and not n.startswith(bridge):
            assert n in src and torch.equal(dst[n],src[n]),f'L1 transfer mismatch:{n}'
            outer_equal+=1
    new_loaded=[n for n in report['loaded'] if n.startswith('body.inner.') and not n.startswith('body.inner.inner.')]
    assert not new_loaded,f'Old checkpoint overwrote inserted L2:{new_loaded}'
    assert model.body.enc_attnres is not None and model.body.inner.enc_attnres is not None
    assert model.body.inner.inner.attnres is not None
    details=dict(loaded=len(report['loaded']),skipped=len(report['skipped']),loaded_keys=report['loaded'],
        skipped_keys=report['skipped'],outer_equal=outer_equal,center_equal=center_equal,l2_loaded=len(new_loaded),
        source_step=ckpt.get('step'),source_best=ckpt.get('best_eval'),params=sum(p.numel() for p in model.parameters()),
        wp=wp,init_note='gentle warmstart; not an exact function-preserving identity')
    details['bridge_init']=getattr(args,'bridge_init','svd')
    if details['bridge_init']=='svd':details['svd']=transplant_bridges(model,src)
    del src,ckpt,dst
    gc.collect()
    return model.to(device),details


def build_optimizer(model,args):
    groups={}
    bridge=('body.up_proj.','body.down_proj.','body.bottleneck_')
    for n,p in model.named_parameters():
        if not p.requires_grad:continue
        new=(n.startswith('body.inner.') and not n.startswith('body.inner.inner.')) or n.startswith(bridge)
        mult=1. if new else args.pretrained_lr_mult
        muon=p.ndim==2 and not n.startswith(('embed.','lm_head.')) and 'engram_prior' not in n
        groups.setdefault((muon,mult),[]).append(p)
    return NorMuonAdamW([dict(params=ps,use_muon=m,lr_mult=k,lr=args.lr*k,muon_lr=args.muon_lr*k,weight_decay=args.wd)
                         for (m,k),ps in groups.items()],lr=args.lr,muon_lr=args.muon_lr,weight_decay=args.wd,
                         use_normuon=True,use_cautious_wd=True)


@torch.no_grad()
def evaluate(model,device,amp):
    was_training=model.training
    model.eval()
    results={}
    for lang,text in EVAL_TEXTS.items():
        ids=torch.tensor(encode_utf8(text,model.cfg.bos_id),device=device)
        with torch.autocast(device.type,dtype=amp,enabled=device.type=='cuda'):
            out=model(ids[:-1].unsqueeze(0),ids[1:].unsqueeze(0))
        results[lang]=float(out['lm_loss'])
        for i in (1,2):results[f'{lang}_L{i}_ratio']=float(out[f'L{i}_ratio'])
        results[f'{lang}_r']=results[f'{lang}_L1_ratio']
        results[f'{lang}_total_ratio']=results[f'{lang}_L1_ratio']*results[f'{lang}_L2_ratio']
    results['mean']=sum(results[k] for k in EVAL_TEXTS)/len(EVAL_TEXTS)
    model.train(was_training)
    return results


@torch.no_grad()
def chunks(model,text,device,amp):
    info=inspect_hierarchical_chunks(model,text,device=device,amp_dtype=amp)
    assert len(info['levels'])==2
    # Each independent line has single | separators; do not conflate levels with ||.
    return '\n'.join(f"L{v['level']} (r_parent={v['ratio_vs_parent']:.4f},r_bytes={v['ratio_vs_bytes']:.4f}): {v['text']}" for v in info['levels'])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--steps',type=int,default=2000)
    ap.add_argument('--seq-len',type=int,default=2048)
    ap.add_argument('--batch-size',type=int,default=2)
    ap.add_argument('--grad-accum',type=int,default=4)
    ap.add_argument('--warmup',type=int,default=100)
    ap.add_argument('--pretrained-lr-mult',type=float,default=.25)
    ap.add_argument('--lr',type=float,default=5e-4)
    ap.add_argument('--muon-lr',type=float,default=.02)
    ap.add_argument('--wd',type=float,default=.05)
    ap.add_argument('--amp',choices=('auto','fp16','bf16'),default='auto')
    ap.add_argument('--grad-checkpoint',action='store_true')
    ap.add_argument('--eval-every',type=int,default=200)
    ap.add_argument('--save-every',type=int,default=200)
    ap.add_argument('--log-every',type=int,default=20)
    ap.add_argument('--seed',type=int,default=1024)
    ap.add_argument('--skip-articles',type=int,default=10000)
    ap.add_argument('--init-ckpt',default=r'E:\dev\ml_proj\checkpoints\2L_110M_local\best.pt' if os.name=='nt' else '/content/H-nets/2L_best.pt')
    ap.add_argument('--out-dir',default=r'E:\dev\ml_proj\checkpoints\3L_150M_t4' if os.name=='nt' else '/content/H-nets/checkpoints/3L_150M_t4')
    ap.add_argument('--bridge-init',choices=('random','svd'),default='svd')
    ap.add_argument('--stop-step',type=int,default=0)
    ap.add_argument('--wandb-project',type=str,default='')
    ap.add_argument('--wandb-name',type=str,default='')
    ap.add_argument('--wandb-id',type=str,default='')
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    if min(args.steps,args.seq_len,args.batch_size,args.grad_accum,args.eval_every,args.save_every,args.log_every)<1:
        ap.error('Positive sizes/intervals required')
    stop_step=args.steps if args.stop_step==0 else args.stop_step
    if not (1<=stop_step<=args.steps):ap.error('stop_step must be in [1, steps]')
    if args.smoke and args.steps!=20:ap.error('Smoke requires20steps')
    outdir=Path(args.out_dir).resolve()
    if outdir==Path(args.init_ckpt).resolve().parent or outdir.name in ('L1_prealign_384','2L_110M_local','2L_Qwen35_8L_split'):
        raise ValueError('Protected existing checkpoint directory')
    outdir.mkdir(parents=True,exist_ok=True)
    if not args.resume and any(outdir.glob('*.pt')):raise FileExistsError('Existing checkpoints; explicit --resume required')
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(4);set_seed(args.seed)
    device=torch.device('cuda');amp=amp_dtype_for(args.amp,device)
    model,transfer=build_model(args,device)
    (outdir/'transfer.json').write_text(json.dumps(transfer,indent=2),encoding='utf-8')
    opt=build_optimizer(model,args)
    scaler=torch.amp.GradScaler('cuda',enabled=amp==torch.float16,init_scale=256.)
    start=updates=skipped=0;best=float('inf');loaded=None;resume_info={}
    if args.resume:
        loaded=torch.load(outdir/'latest.pt',map_location='cpu',weights_only=False)
        allowed=('resume','out_dir','init_ckpt','seq_len','batch_size','grad_accum','amp','grad_checkpoint','log_every','save_every','eval_every','stop_step','wandb_project','wandb_name','wandb_id')
        for k,v in loaded['args'].items():
            if k not in allowed and vars(args).get(k)!=v:raise ValueError(f'Changed training recipe:{k}')
        model.load_state_dict(loaded['model'],strict=True);opt.load_state_dict(loaded['optimizer'])
        if loaded['scaler']:scaler.load_state_dict(loaded['scaler'])
        start,updates,skipped,best=(loaded[k] for k in ('step','updates','skipped','best_eval'))
    stream=CheckpointWikiStream(seq_len=args.seq_len,batch_size=args.batch_size,bos_id=model.cfg.bos_id,seed=42,skip_articles=args.skip_articles)
    if loaded is not None:
        resume_info=load_stream_flexible(stream,loaded['stream'])
        resume_info['old_geometry']={k:loaded['args'][k] for k in ('seq_len','batch_size','grad_accum')}
        resume_info['new_geometry']={k:vars(args)[k] for k in ('seq_len','batch_size','grad_accum')}
        restore_rng(loaded['rng'])
    del loaded
    wb=None
    if args.wandb_project:
        import wandb
        wb=wandb.init(project=args.wandb_project,name=args.wandb_name or outdir.name,
                      id=args.wandb_id or None,resume='allow',config=vars(args))
    def emit(row):
        with (outdir/'train_log.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        print(json.dumps(row,ensure_ascii=False),flush=True)
        if wb is not None:
            ev=row.get('event')
            if ev=='train':
                wb.log({f'train/{k}':row[k] for k in ('train_lm','L1_ratio','L2_ratio','total_ratio','grad_norm','lr_mult','scale','peak_MiB','seconds_per_step') if k in row},step=row['step'])
            elif ev=='eval':
                wb.log({f'eval/{k}':v for k,v in row['eval'].items() if isinstance(v,(int,float))},step=row['step'])
    def save(name,step):
        payload=dict(model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=rng_state(),
                     stream=stream.state_dict(),args=vars(args),step=step,updates=updates,skipped=skipped,best_eval=best,
                     config=asdict(model.cfg),preset='3L_150M_384')
        save_checkpoint_atomic(outdir/name,payload)
        emit(dict(event='checkpoint',step=step,file=name,stream_batches=stream.batches))
    groups=[dict(muon=g['use_muon'],lr_mult=g['lr_mult'],params=sum(p.numel() for p in g['params'])) for g in opt.param_groups]
    emit(dict(event='start',pid=os.getpid(),args=vars(args),start_step=start,amp=str(amp),scale=scaler.get_scale(),
              gpu=torch.cuda.get_device_name(),torch=torch.__version__,optimizer_groups=groups,resume=resume_info,
              transfer={k:transfer[k] for k in ('loaded','skipped','outer_equal','center_equal','l2_loaded','params')}))
    torch.cuda.reset_peak_memory_stats();wall=time.perf_counter();compute=[];ratios=[]
    for step in range(start+1,stop_step+1):
        mult=wsd_lr_mult(step,args.steps,args.warmup,decay_frac=.25)
        for g in opt.param_groups:
            g['lr']=args.lr*mult*g['lr_mult'];g['muon_lr']=args.muon_lr*mult*g['lr_mult']
            if g['use_muon']:g['momentum']=mom_warmup_val(step,args.warmup)
        opt.zero_grad(set_to_none=True);lm=r1=r2=compute_sec=0.;bad=False
        for micro in range(args.grad_accum):
            x,y=stream.next_batch();x,y=x.cuda(),y.cuda()
            torch.cuda.synchronize();t=time.perf_counter()
            with torch.autocast('cuda',dtype=amp):out=model(x,y);loss=out['loss']/args.grad_accum
            if not bool(torch.isfinite(loss)):bad=True;break
            scaler.scale(loss).backward()
            lm+=float(out['lm_loss'].detach())/args.grad_accum
            r1+=float(out['L1_ratio'].detach())/args.grad_accum;r2+=float(out['L2_ratio'].detach())/args.grad_accum
            torch.cuda.synchronize();compute_sec+=time.perf_counter()-t
            del out,loss,x,y
        gn=float('nan')
        if bad:skipped+=1
        else:
            torch.cuda.synchronize();t=time.perf_counter();scaler.unscale_(opt)
            gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
            if math.isfinite(gn):scaler.step(opt);updates+=1
            else:skipped+=1
            scaler.update();torch.cuda.synchronize();compute_sec+=time.perf_counter()-t
        opt.zero_grad(set_to_none=True);compute.append(compute_sec);ratios.append((r1,r2))
        if step==start+1 or step%args.log_every==0 or step==stop_step or bad or not math.isfinite(gn):
            sec=(time.perf_counter()-wall)/(step-start)
            emit(dict(event='train',step=step,updates=updates,skipped=skipped,train_lm=lm,L1_ratio=r1,L2_ratio=r2,
                      total_ratio=r1*r2,grad_norm=gn,lr_mult=mult,scale=scaler.get_scale(),peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                      compute_seconds=compute_sec,seconds_per_step=sec,eta_minutes=(stop_step-step)*sec/60))
        if step%args.eval_every==0 or step==stop_step:
            rng=rng_state();ev=evaluate(model,device,amp)
            previews={lang:chunks(model,text,device,amp) for lang,text in [('ko','대한민국의 수도 서울은 한강을 중심으로 발전했다.'),('en','Hierarchical models learn dynamic byte boundaries.'),('ja','日本語の文章から単語の境界を見つける。')]}
            restore_rng(rng);emit(dict(event='eval',step=step,eval=ev,chunks=previews))
            if not math.isfinite(ev['mean']):raise FloatingPointError('Nonfinite eval')
            if ev['mean']<best:best=ev['mean'];save('best.pt',step)
        if step==int(round(args.steps*.75)):save('stable.pt',step)
        if step%args.save_every==0 or step in (stop_step,args.steps,int(round(args.steps*.75))):save('latest.pt',step)
        if step%1000==0:save(f'step_{step:05d}.pt',step)
    peak=torch.cuda.max_memory_allocated()/2**20
    if args.smoke:
        assert updates==20 and skipped==0,(updates,skipped)
        assert ratios==[] or all(0<a<1 and 0<b<1 for a,b in ratios),ratios
        assert (outdir/'best.pt').is_file() and (outdir/'latest.pt').is_file()
    summary=dict(event='complete',step=stop_step,target_steps=args.steps,updates=updates,skipped=skipped,best_eval=best,peak_MiB=peak,
                 mean_compute_seconds=sum(compute)/len(compute) if compute else None,
                 mean_wall_seconds=(time.perf_counter()-wall)/len(compute) if compute else None,
                 ratios_minmax={f'L{i+1}':[min(v[i] for v in ratios),max(v[i] for v in ratios)] for i in (0,1)} if ratios else {})
    emit(summary);(outdir/('resume-check.json' if start==stop_step else 'summary.json')).write_text(json.dumps(summary,indent=2),encoding='utf-8')
    if not args.smoke:
        model.eval()
        for prompt in ('대한민국의 수도는 ','Artificial intelligence ','日本語の文章は'):
            with torch.autocast('cuda',dtype=amp):ids=model.generate(torch.tensor([encode_utf8(prompt,model.cfg.bos_id)],device=device),96,.8,use_cache=False)
            text=decode_utf8(ids[0].tolist());emit(dict(event='sample',prompt=prompt,text=text,chunks=chunks(model,text,device,amp)))
    if wb is not None:wb.finish()


if __name__=='__main__':main()

"""Exact finite HO Gaussian pair integrals using Python and SciPy quadrature.

Cartesian Gaussian integrals are polynomial Gauss-Hermite integrals after
rotating to center and relative coordinates. Cylindrical and spherical
changes of basis are unitary. Both spin channels and Kramers exchange are
retained; no external HFBTHO process or platform library is needed.
"""
from time import perf_counter
import numpy as np
from scipy.special import eval_genlaguerre,eval_hermite,gammaln,roots_hermite
from finite_nucleus.basis.ho_basis_bridge import cylindrical_states, overlap_matrix
from finite_nucleus.pairing.pairing import D1S


def transform_gram_blocks(gram,transforms):
    offset=0
    for block in transforms:
        width=len(block);gram[offset:offset+width,:]=block.T@gram[offset:offset+width,:];offset+=width
    offset=0
    for block in transforms:
        width=len(block);gram[:,offset:offset+width]=gram[:,offset:offset+width]@block;offset+=width
    return gram


def gaussian_axis_integrals(nmax,length,mu):
    """Return <i,j|exp(-(x1-x2)^2/mu^2)|k,l> in normalized 1D HO states."""
    nodes,weights=roots_hermite(2*nmax+1)
    ratio=1+2*(length/mu)**2
    left=(nodes[:,None]+nodes[None,:]/np.sqrt(ratio))/np.sqrt(2)
    right=(nodes[:,None]-nodes[None,:]/np.sqrt(ratio))/np.sqrt(2)
    normal=np.exp(-.25*np.log(np.pi)-.5*(np.arange(nmax+1)*np.log(2)+gammaln(np.arange(nmax+1)+1)))
    a=np.stack([normal[n]*eval_hermite(n,left).ravel() for n in range(nmax+1)],axis=1)
    b=np.stack([normal[n]*eval_hermite(n,right).ravel() for n in range(nmax+1)],axis=1)
    weight=(weights[:,None]*weights[None,:]/np.sqrt(ratio)).ravel()
    aa=np.einsum('qi,qk->qik',a,a).reshape(len(a),-1)
    bb=np.einsum('qj,ql->qjl',b,b).reshape(len(b),-1)
    return (aa.T@(weight[:,None]*bb)).reshape((nmax+1,)*4).transpose(0,2,1,3)


def _xy_transform(nmax):
    labels=sorted(((nr,nl) for nr in range(nmax//2+1) for nl in range(-nmax,nmax+1)
                   if 2*nr+abs(nl)<=nmax),key=lambda p:(2*p[0]+abs(p[1]),p[1]))
    cart=[(nx,ny) for nx in range(nmax+1) for ny in range(nmax+1-nx)]
    x,w=roots_hermite(nmax+1);xx,yy=np.meshgrid(x,x,indexing='ij');r2=xx*xx+yy*yy
    weight=w[:,None]*w[None,:]
    matrix=np.zeros((len(labels),len(cart)),complex)
    for a,(nr,nl) in enumerate(labels):
        ell=abs(nl)
        norm=np.exp(.5*(gammaln(nr+1)-gammaln(nr+ell+1)-np.log(np.pi)))
        polynomial=norm*(xx+(1j if nl>=0 else -1j)*yy)**ell*eval_genlaguerre(nr,ell,r2)
        for c,(nx,ny) in enumerate(cart):
            if nx+ny!=2*nr+ell:continue
            norm_cart=np.exp(-.5*(np.log(np.pi)+(nx+ny)*np.log(2)+gammaln(nx+1)+gammaln(ny+1)))
            matrix[a,c]=np.sum(weight*polynomial*norm_cart*eval_hermite(nx,xx)*eval_hermite(ny,yy))
    error=float(np.max(np.abs(matrix@matrix.conj().T-np.eye(len(labels)))))
    if error>2e-11:raise RuntimeError('Cartesian/cylindrical HO transform is not unitary')
    return labels,np.asarray(cart),matrix,error


def _xy_integrals(axis,cart,transform):
    nx,ny=cart.T
    tensor=axis[nx[:,None,None,None],nx[None,:,None,None],nx[None,None,:,None],nx[None,None,None,:]]
    tensor=tensor*axis[ny[:,None,None,None],ny[None,:,None,None],ny[None,None,:,None],ny[None,None,None,:]]
    tensor=np.einsum('ai,ijkl->ajkl',transform.conj(),tensor,optimize=True)
    tensor=np.einsum('bj,ajkl->abkl',transform.conj(),tensor,optimize=True)
    tensor=np.einsum('ck,abkl->abcl',transform,tensor,optimize=True)
    tensor=np.einsum('dl,abcl->abcd',transform,tensor,optimize=True)
    if np.max(np.abs(tensor.imag))>2e-11:raise RuntimeError('Unexpected complex Gaussian spatial integral')
    return tensor.real


def _cylindrical_gram(labels,pairs,length,parameters,nmax):
    spatial_dimension=(nmax+1)*(nmax+2)//2
    if spatial_dimension**4*32>256*1024**2 or len(pairs)**2*8>1024**3:
        raise MemoryError('Exact Gaussian pair buffers exceed the Python memory bound; reduce shells')
    radial,cart,change,error=_xy_transform(nmax)
    lookup={label:i for i,label in enumerate(radial)}
    z=np.asarray([a[0] for a in labels]);xy=np.asarray([lookup[a[1],a[2]] for a in labels])
    reverse=np.asarray([lookup[a[1],-a[2]] for a in labels])
    spin=np.asarray([a[3] for a in labels]);component=np.asarray([a[4] for a in labels])
    pairs=np.asarray(pairs);a,b=pairs.T
    size=len(pairs)
    # Keep intermediates below 256 MiB and the final pair Gram below 1 GiB.
    if len(cart)**4*32>256*1024**2 or size*size*8>1024**3:
        raise MemoryError('Exact Gaussian pair buffers exceed the Python memory bound; reduce shells')
    gram=np.zeros((size,size))
    rows=max(1,min(size,4*1024**2//max(1,size*8)))
    for mu,W,B,H,M in zip(parameters.mu,parameters.W,parameters.B,parameters.H,parameters.M):
        axis=gaussian_axis_integrals(nmax,length,mu);spatial=_xy_integrals(axis,cart,change)
        for start in range(0,size,rows):
            stop=min(size,start+rows);aa=a[start:stop,None];bb=b[start:stop,None];cc=a[None,:];dd=b[None,:]
            same=(spin[aa]==spin[cc])&(spin[bb]==spin[dd])
            swapped=(spin[aa]==-spin[dd])&(spin[bb]==-spin[cc])
            direct=(component[aa]==component[cc])&(component[bb]==component[dd])
            exchange=(component[aa]==component[dd])&(component[bb]==component[cc])
            first=axis[z[aa],z[bb],z[cc],z[dd]]*spatial[xy[aa],reverse[bb],xy[cc],reverse[dd]]
            second=axis[z[aa],z[bb],z[dd],z[cc]]*spatial[xy[aa],reverse[bb],reverse[dd],xy[cc]]
            # Conjugating the physical lower-component i phase changes the
            # crossed GG/FF endpoint sign under particle exchange.
            phase=np.where(component[aa]==component[bb],1.,-1.)
            gram[start:stop]+=2*spin[bb]*spin[dd]*(
                first*direct*((W-H)*same+(B-M)*swapped)
                -second*exchange*phase*((W-H)*swapped+(B-M)*same))
    return gram,error


def native_gram(space,*,parameters=D1S,quadrature_order=32,components='dirac'):
    """Compatibility name for the Python antisymmetric pair Gram builder."""
    if components not in ('upper','dirac'):raise ValueError('Require upper or dirac components')
    if not 2<=space.shells<=12:raise ValueError('Require NF2 through NF12')
    if isinstance(quadrature_order,bool) or not isinstance(quadrature_order,(int,np.integer)) or quadrature_order<2:
        raise ValueError('quadrature_order must be an integer >=2')
    tick=perf_counter();nmax=space.shells+(components=='dirac');allcyl=cylindrical_states(nmax)
    labels=[];pairs=[];entries=[];transforms=[];orthogonality=0.
    for key,sectors in space.sectors.items():
        dim=len(space.kinetic[key]);C=np.zeros((dim,dim));row=0
        for component in ((0,1) if components=='dirac' else (0,)):
            indices=[];spherical=[]
            for k,(i,j,nu) in sectors.items():
                count=nu if component==0 else j-i-nu;begin=i if component==0 else i+nu
                for n in range(count):
                    indices.append(begin+n);spherical.append(dict(n=n,kappa=k if component==0 else -k,twice_m=key[0]))
            group=sorted((a for a in allcyl if a['N']<=space.shells+component and
                         (a['twice_omega'],(-1)**(a['N']+component))==key),key=lambda a:(a['nl'],a['ns'],a['nr'],a['nz']))
            if len(group)!=len(indices):raise RuntimeError('Incomplete cylindrical component')
            if not indices:continue
            overlap=overlap_matrix(group,spherical,oscillator_length=space.b,
                                   laguerre_order=quadrature_order,hermite_order=quadrature_order)
            C[np.ix_(np.arange(row,row+len(group)),indices)]=overlap;row+=len(group)
            labels.extend([[a[n] for n in ('nz','nr','nl','ns')]+[component] for a in group])
        C=C[:row]
        if row:
            error=float(np.max(np.abs(C@C.T-np.eye(row))));orthogonality=max(orthogonality,error)
            if error>2e-11:raise RuntimeError('Spherical/cylindrical transform is not orthogonal')
        offset=len(labels)-row
        # Upper-only transforms have zero rows/columns for lower components.
        for a in range(row):
            for b in range(row):pairs.append((offset+a,offset+b))
        transforms.append(np.kron(C,C))
        entries.extend((key,a,b) for a in range(dim) for b in range(dim))
    pair_dimension=len(pairs)
    output_dimension=len(entries)
    if max(pair_dimension,output_dimension)**2*16>1024**3:raise MemoryError('Pair Gram exceeds 1 GiB working bound')
    built=perf_counter();gram,cartesian_error=_cylindrical_gram(labels,pairs,space.b,parameters,nmax)
    gram_seconds=perf_counter()-built
    if components=='dirac':gram=transform_gram_blocks(gram,transforms)
    else:
        transformed=np.empty((output_dimension,output_dimension));ro=0;rs=0
        for left in transforms:
            co=0;cs=0
            for right in transforms:
                transformed[ro:ro+left.shape[1],co:co+right.shape[1]]=left.T@gram[rs:rs+left.shape[0],cs:cs+right.shape[0]]@right
                co+=right.shape[1];cs+=right.shape[0]
            ro+=left.shape[1];rs+=left.shape[0]
        gram=transformed
    return gram,entries,dict(backend='python',native_setup_seconds=built-tick,native_gram_seconds=gram_seconds,
        total_setup_seconds=perf_counter()-tick,transform_error=max(orthogonality,cartesian_error),
        pair_dimension=pair_dimension,library_sha256=None)

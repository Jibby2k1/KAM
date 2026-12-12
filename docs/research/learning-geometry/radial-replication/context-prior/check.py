from scale import *
t.set_num_threads(1);t.manual_seed(11)
x=t.randint(0,2046,(12,151))
tables=[t.tensor(a) for a in base_tables(x.numpy(),x.numpy(),x.numpy())]
m=make(192,'dot',31,'cpu')
s,base,beta=evaluate(m,x,[x],tables)
np.testing.assert_allclose(s[:,7],np.roll(s[:,0],6),atol=1e-7)
assert s[:,3].mean()<=min(s[:,1].mean(),s[:,2].mean())+1e-5
y=x.clone();y[:,60:]=0
r=evaluate(m,x,[y],tables)
assert beta==r[2]
t.testing.assert_close(m(y)[0][:,:60],m(x)[0][:,:60])
print('Synthetic context, donor, frozen selection and count normalization checks passed.')

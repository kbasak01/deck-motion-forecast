% run_case.m -- drive MSS waveMotionRAO over one realization and dump 6-DOF motion.
%
% Reads a case file written by scripts/mss_octave_check.py (wave grid, phases, time axis) and
% writes the motion as CSV.
%
% Usage:  octave --no-gui --quiet --eval "run_case('case.mat','out.csv')"
%
% Output units: eta rows 1-3 in metres, rows 4-6 in radians; eta_dot per second. SNAME signs
% (z down).

function run_case(case_path, out_path)

  here = fileparts(mfilename('fullpath'));
  addpath(genpath(fullfile(here, 'upstream', 'LIBRARY')));
  addpath(here);

  S = load(case_path);
  % scipy.io.savemat does not preserve the RAO cell arrays, so the hull is read here.
  V = load(fullfile(here, 'upstream', 'HYDRO', 'vessels_shipx', 's175', 's175.mat'));
  vessel = V.vessel;
  Omega  = S.Omega(:);
  Amp    = S.Amp(:);
  phases = S.phases(:);
  t      = S.t(:);
  U      = double(S.U);
  beta   = double(S.beta_wave);
  nFreq  = numel(Omega);

  % waveMotionRAO keeps its RAO interpolation in a `persistent` variable: clear it, or a new
  % Omega grid would reuse the old one.
  clear -f waveMotionRAO_seeded;

  S_M = ones(nFreq, 1);   % only size(S_M,2)==1 is used: selects the no-spreading branch
  mu  = 0;

  n = numel(t);
  eta     = zeros(6, n);
  eta_dot = zeros(6, n);
  elev    = zeros(1, n);

  for k = 1:n
    [e, v, ~, w] = waveMotionRAO_seeded( ...
        t(k), S_M, Amp, Omega, mu, vessel, U, 0.0, beta, nFreq, phases);
    eta(:, k)     = e;
    eta_dot(:, k) = v;
    elev(k)       = w;
  end

  out = [t(:), eta.', eta_dot.', elev(:)];
  hdr = {'t','eta1','eta2','eta3','eta4','eta5','eta6', ...
         'etadot1','etadot2','etadot3','etadot4','etadot5','etadot6','elevation'};
  fid = fopen(out_path, 'w');
  fprintf(fid, '%s', hdr{1});
  fprintf(fid, ',%s', hdr{2:end});
  fprintf(fid, '\n');
  fclose(fid);
  dlmwrite(out_path, out, '-append', 'precision', '%.12g');

  printf('wrote %d rows to %s\n', n, out_path);
end

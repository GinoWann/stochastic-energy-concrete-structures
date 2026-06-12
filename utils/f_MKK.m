function [ST_NE] = f_MKK(L_NE,A,I,Ec)


ST_NE = zeros(6,6);    %Local stiffness matrix of element NE

ST_NE(3,2) = 6*Ec*I/L_NE^2;
ST_NE(4,1) = -Ec*A/L_NE;
ST_NE(5,2) = -12*Ec*I/L_NE^3;
ST_NE(5,3) = -ST_NE(3,2);
ST_NE(6,2) = ST_NE(3,2);
ST_NE(6,3) = 2*Ec*I/L_NE;
ST_NE(6,5) = -ST_NE(3,2);

ST_NE = ST_NE + ST_NE';

ST_NE(1,1) = Ec*A/L_NE;
ST_NE(2,2) = 12*Ec*I/L_NE^3;
ST_NE(3,3) = 4*Ec*I/L_NE;
ST_NE(4,4) = ST_NE(1,1);
ST_NE(5,5) = ST_NE(2,2);
ST_NE(6,6) = ST_NE(3,3);


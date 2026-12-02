grant ALL ON SCHEMA public to PUBLIC;
GRANT ALL ON ALL TABLES IN SCHEMA public TO PUBLIC;
REVOKE UPDATE ON model FROM PUBLIC;CREATE ROLE base_user;
SET ROLE base_user;
-- revoke super user permissions on database for use